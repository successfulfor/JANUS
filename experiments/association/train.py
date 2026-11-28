#!/usr/bin/env python3
"""Train the v4 graph--Sysdig retriever with max pooling over all event chunks.

The original v3 encoder silently truncated every execution to its first 32
events.  v4 encodes every non-overlapping 32-event chunk and treats the best
matching chunk as the evidence instance for a capability--execution pair.
Audit remains collection-time supervision only.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from causal_permission_prefix import ACTOR_POLICIES

from train_association import (
    PermissionGraphEncoder, SysdigSequenceEncoder, build_vocab, event_tokens,
    graph_batch, ids, multi_positive_nce, rows, seed, static_tokens,
    sequence_batch, write_json,
)


WIDTH = 32
HARD_NEGATIVE_TYPES = {
    "hard_same_resource_wrong_capability",
    "hard_same_verb_wrong_capability",
}


def epoch_starts(count, batch_size, steps=None):
    starts = list(range(0, count, batch_size))
    if steps is None: return starts
    if steps < 1 or not starts: raise ValueError('fixed update budget needs positive steps and training pairs')
    return [starts[index % len(starts)] for index in range(steps)]


def feature_version(pair_dir: Path) -> str:
    report = pair_dir / "dataset_report.json"
    if report.is_file():
        value = str(json.loads(report.read_text(encoding="utf-8")).get("feature_version") or "")
        candidate = value.rsplit("-", 1)[-1]
        if candidate in {"v4", "v5"}:
            return candidate
    return "v4"


def chunks(episode: Dict[str, Any]) -> list[Dict[str, Any]]:
    events = sorted(episode.get("sysdig_support") or [], key=lambda x: (int(x.get("ts_ns") or 0), int(x.get("raw_line_number") or 0)))
    return [{"sysdig_support": events[start:start + WIDTH]} for start in range(0, len(events), WIDTH)] or [{"sysdig_support": []}]


def score_matrix(graph: PermissionGraphEncoder, sequence: SysdigSequenceEncoder, caps: Sequence[Dict[str, Any]], episodes: Sequence[Dict[str, Any]], static_vocab: Dict[str, int], event_vocab: Dict[str, int], device: torch.device, temperature: float) -> torch.Tensor:
    """Return capability x episode scores, max-pooled over every event chunk."""
    gx, go = graph_batch(caps, static_vocab, device)
    cap_vectors = graph(gx, go)
    parts: list[Dict[str, Any]] = []
    owners: list[int] = []
    for owner, episode in enumerate(episodes):
        part = chunks(episode)
        parts.extend(part); owners.extend([owner] * len(part))
    sx, so, sl = sequence_batch(parts, event_vocab, device)
    chunk_vectors = sequence(sx, so, sl)
    raw = cap_vectors @ chunk_vectors.T / temperature
    return torch.stack([raw[:, [index for index, value in enumerate(owners) if value == owner]].max(dim=1).values for owner in range(len(episodes))], dim=1)


def encode_chunk_vectors(sequence: SysdigSequenceEncoder, episodes: Sequence[Dict[str, Any]], event_vocab: Dict[str, int], device: torch.device, batch_size: int) -> Dict[str, np.ndarray]:
    result: Dict[str, np.ndarray] = {}
    sequence.eval()
    with torch.no_grad():
        for episode in episodes:
            part = chunks(episode); vectors = []
            for start in range(0, len(part), batch_size):
                sx, so, sl = sequence_batch(part[start:start + batch_size], event_vocab, device)
                vectors.append(sequence(sx, so, sl).cpu().numpy())
            result[episode["episode_id"]] = np.concatenate(vectors, axis=0)
    return result


def encode_cap_vectors(graph: PermissionGraphEncoder, caps: Sequence[Dict[str, Any]], static_vocab: Dict[str, int], device: torch.device, batch_size: int) -> Dict[str, np.ndarray]:
    if hasattr(graph.embedding, 'features') and any(token not in static_vocab for cap in caps for token in static_tokens(cap)):
        raise ValueError('semantic static registry lacks a token; refusing silent UNK fallback')
    result: Dict[str, np.ndarray] = {}
    graph.eval()
    with torch.no_grad():
        for start in range(0, len(caps), batch_size):
            part = caps[start:start + batch_size]; gx, go = graph_batch(part, static_vocab, device)
            result.update({row["capability_id"]: vector for row, vector in zip(part, graph(gx, go).cpu().numpy())})
    return result


def relation_score(cap: str, episode: str, cap_vectors: Dict[str, np.ndarray], chunk_vectors: Dict[str, np.ndarray], temperature: float) -> float:
    """The BCE evidence score: max_chunk(z @ v / T)."""
    return float(np.max(chunk_vectors[episode] @ cap_vectors[cap]) / temperature)


def retrieval(caps: Sequence[Dict[str, Any]], episodes: Sequence[Dict[str, Any]], positives: Dict[str, set[str]], cap_vectors: Dict[str, np.ndarray], chunk_vectors: Dict[str, np.ndarray], split: str, temperature: float) -> dict[str, Any]:
    queries = [row for row in caps if row.get("split") == split and row["capability_id"] in positives]
    candidates = [row for row in episodes if row.get("split") == split]
    if not queries or not candidates:
        return {"queries": len(queries), "candidates": len(candidates)}
    candidate_ids = [row["episode_id"] for row in candidates]; ranks = []
    for cap in queries:
        scores = np.asarray([relation_score(cap["capability_id"], episode, cap_vectors, chunk_vectors, temperature) for episode in candidate_ids])
        order = np.argsort(-scores); matches = positives[cap["capability_id"]]
        ranks.append(min(index + 1 for index, value in enumerate(order) if candidate_ids[value] in matches))
    return {"queries": len(queries), "candidates": len(candidates), "mrr": float(np.mean([1 / rank for rank in ranks])), "recall_at_1": float(np.mean([rank <= 1 for rank in ranks])), "recall_at_5": float(np.mean([rank <= 5 for rank in ranks])), "recall_at_10": float(np.mean([rank <= 10 for rank in ranks])), "median_rank": float(np.median(ranks))}


def relation_rows(pairs: Sequence[Dict[str, Any]], caps: Dict[str, Dict[str, Any]], episodes: Dict[str, Dict[str, Any]], split: str) -> list[Dict[str, Any]]:
    return [row for row in pairs if caps.get(row["capability_id"], {}).get("split") == split and row.get("episode_id") in episodes]


def probability(score: float, scale: float, bias: float) -> float:
    value = max(-60.0, min(60.0, score * scale + bias))
    return float(1 / (1 + np.exp(-value)))


def classification(rows_: Sequence[Dict[str, Any]], cap_vectors: Dict[str, np.ndarray], chunk_vectors: Dict[str, np.ndarray], threshold: float, scale: float, bias: float, temperature: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    predicted = []
    for row in rows_:
        value = probability(relation_score(row["capability_id"], row["episode_id"], cap_vectors, chunk_vectors, temperature), scale, bias)
        predicted.append({**row, "evidence_probability": value, "association": value >= threshold})
    tp = sum(item["label"] and item["association"] for item in predicted); fp = sum(not item["label"] and item["association"] for item in predicted); fn = sum(item["label"] and not item["association"] for item in predicted); tn = sum(not item["label"] and not item["association"] for item in predicted)
    return {"pairs": len(predicted), "positive": tp + fn, "threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn), "f1": 2 * tp / max(1, 2 * tp + fp + fn), "false_positive_types": {kind: sum(not item["label"] and item["association"] and item.get("negative_type") == kind for item in predicted) for kind in sorted({item.get("negative_type", "") for item in predicted if not item["label"]})}}, predicted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-dir", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50); parser.add_argument("--batch-size", type=int, default=24); parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=.12); parser.add_argument("--learning-rate", type=float, default=1e-3); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--device", default="auto")
    parser.add_argument("--hard-negative-ratio", type=float, default=0.0); parser.add_argument("--hard-margin", type=float, default=.15)
    parser.add_argument('--validation-only', action='store_true', help='exclude held-out test inputs/labels and leave test evaluation for a frozen run')
    parser.add_argument('--steps-per-epoch', type=int, default=None, help='fixed update budget for base-only augmentation ablation; cycle training positives only')
    parser.add_argument('--static-features', type=Path, help='optional frozen pretrained token features and train-only vocabulary')
    parser.add_argument('--operation-supervision', action='store_true', help='training-only verb/resource/subresource CE on verified positive prefixes')
    parser.add_argument('--lambda-multi',type=float,default=1.)
    parser.add_argument('--lambda-bce',type=float,default=1.)
    parser.add_argument('--lambda-rank',type=float,default=1.)
    parser.add_argument('--diagnostics-dir',type=Path,required=True)
    args = parser.parse_args()
    from loss_helpers import LossRecorder,weighted_objective
    weights=(args.lambda_multi,args.lambda_bce,args.lambda_rank)
    weighted_objective([0.,0.,0.],weights)
    if args.operation_supervision:raise ValueError('loss study does not add auxiliary objectives')
    if args.operation_supervision and args.static_features is None:
        raise ValueError('operation supervision requires the semantic static encoder')
    if args.output_dir.exists(): raise SystemExit(f"refusing to overwrite existing output directory: {args.output_dir}")
    seed(args.seed); device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cpu": torch.set_num_threads(1)
    caps = list(rows(args.pair_dir / "capabilities.jsonl")); episodes = [row for row in rows(args.pair_dir / "episodes.jsonl") if row.get("sysdig_support")]
    if args.validation_only:
        caps = [row for row in caps if row['split'] in ('train', 'val')]
        episodes = [row for row in episodes if row['split'] in ('train', 'val')]
    input_feature_version = feature_version(args.pair_dir)
    input_report=json.loads((args.pair_dir/'dataset_report.json').read_text()) if (args.pair_dir/'dataset_report.json').is_file() else {}
    prefix_actor_policy=input_report.get('prefix_actor_policy','mapped_source_v1')
    if prefix_actor_policy not in ACTOR_POLICIES:
        raise ValueError('unknown training prefix actor policy')
    cap_by_id = {row["capability_id"]: row for row in caps}; episode_by_id = {row["episode_id"]: row for row in episodes}; pairs = list(rows(args.pair_dir / "pairs.jsonl"))
    positives: Dict[str, set[str]] = defaultdict(set)
    for row in pairs:
        if row.get("label") and row.get("episode_id") in episode_by_id and row.get('capability_id') in cap_by_id: positives[row["capability_id"]].add(row["episode_id"])
    train_positive = [(cap, ep) for cap, linked in positives.items() for ep in linked if cap_by_id[cap]["split"] == "train" and episode_by_id[ep]["split"] == "train"]
    train_negative_rows = [row for row in relation_rows(pairs, cap_by_id, episode_by_id, "train") if not row["label"]]
    train_negative = [(row["capability_id"], row["episode_id"]) for row in train_negative_rows]
    if not train_positive or not train_negative: raise SystemExit("need observable positive and negative training relations")
    static_vocab = build_vocab(static_tokens(cap_by_id[cap]) for cap, _ in train_positive)
    static_features = None
    if args.static_features is not None:
        artifact = torch.load(args.static_features, map_location='cpu', weights_only=True)
        if artifact.get('version') != 'minilm_shared_projection_v1' or artifact.get('splits_read') != ['A_train', 'B_benign_train']:
            raise ValueError('unsupported static feature artifact or split provenance')
        static_vocab = artifact['static_vocab']
        static_features = artifact['features']
        if sorted(static_vocab.values()) != list(range(len(static_vocab))) or len(static_features) != len(static_vocab):
            raise ValueError('static vocabulary/feature alignment differs')
        if any(token not in static_vocab for cap in caps for token in static_tokens(cap)):
            raise ValueError('unsupported validation static token; do not silently collapse to UNK')
    event_vocab = build_vocab(event_tokens(event) for _, episode in train_positive for event in episode_by_id[episode]["sysdig_support"])
    hard_by_cap: Dict[str, list[str]] = defaultdict(list); control_by_cap: Dict[str, list[str]] = defaultdict(list)
    random_negative: list[tuple[str, str]] = []
    for row in train_negative_rows:
        pair = (row["capability_id"], row["episode_id"])
        if row.get("negative_type") in HARD_NEGATIVE_TYPES: hard_by_cap[pair[0]].append(pair[1])
        elif row.get("negative_type") == "granted_but_not_used": control_by_cap[pair[0]].append(pair[1])
        else: random_negative.append(pair)
    graph = PermissionGraphEncoder(len(static_vocab), args.dim).to(device); sequence = SysdigSequenceEncoder(len(event_vocab), args.dim).to(device)
    if static_features is not None:
        from semantic_static_encoder import semantic_graph
        graph = semantic_graph(static_features, args.dim).to(device)
    if args.operation_supervision:
        from operation_auxiliary import add_operation_heads, operation_catalog, operation_loss
        add_operation_heads(graph, args.dim)
        graph.to(device)
        field_catalog = operation_catalog([cap_by_id[c] for c, _ in train_positive])
    scale = nn.Parameter(torch.tensor(1.0, device=device)); bias = nn.Parameter(torch.tensor(0.0, device=device))
    if args.lambda_bce==0:
        scale.requires_grad_(False);bias.requires_grad_(False)
    optimizer = torch.optim.AdamW(list(graph.parameters()) + list(sequence.parameters()) + [scale, bias], lr=args.learning_rate, weight_decay=1e-4)
    recorder=LossRecorder(args.diagnostics_dir,weights,list(graph.parameters())+list(sequence.parameters()))
    history = []; best_key = (-1.0, -1.0); best_state = None
    for epoch in range(1, args.epochs + 1):
        graph.train(); sequence.train(); random.shuffle(train_positive); losses = []; operation_losses = []
        for start in epoch_starts(len(train_positive), args.batch_size, args.steps_per_epoch):
            batch = train_positive[start:start + args.batch_size]; cap_rows = [cap_by_id[cap] for cap, _ in batch]; ep_rows = [episode_by_id[ep] for _, ep in batch]
            logits = score_matrix(graph, sequence, cap_rows, ep_rows, static_vocab, event_vocab, device, args.temperature)
            positive = torch.tensor([[ep in positives[cap] for _, ep in batch] for cap, _ in batch], dtype=torch.bool, device=device)
            contrastive = multi_positive_nce(logits, positive)
            hard_count = int(len(batch) * args.hard_negative_ratio)
            control_count = min(max(0, len(batch) // 6), len(train_negative) - hard_count)
            random_count = len(batch) - hard_count - control_count
            hard_pool = [(cap, random.choice(hard_by_cap[cap])) for cap, _ in batch if hard_by_cap[cap]]
            control_pool = [(cap, random.choice(control_by_cap[cap])) for cap, _ in batch if control_by_cap[cap]]
            negatives = (random.choices(hard_pool, k=hard_count) if hard_pool else []) + (random.choices(control_pool, k=control_count) if control_pool else [])
            negatives += random.choices(random_negative or train_negative, k=len(batch) - len(negatives))
            relation = batch + negatives
            evidence = torch.diag(score_matrix(graph, sequence, [cap_by_id[cap] for cap, _ in relation], [episode_by_id[ep] for _, ep in relation], static_vocab, event_vocab, device, args.temperature))
            targets = torch.tensor([1.0] * len(batch) + [0.0] * len(negatives), device=device)
            ranking = torch.tensor(0.0, device=device)
            hard_relation=[]
            if args.hard_negative_ratio and hard_pool:
                hard_relation = [(index, cap, random.choice(hard_by_cap[cap])) for index, (cap, _) in enumerate(batch) if hard_by_cap[cap]]
                if hard_relation:
                    hard_score = torch.diag(score_matrix(graph, sequence, [cap_by_id[cap] for _, cap, _ in hard_relation], [episode_by_id[ep] for _, _, ep in hard_relation], static_vocab, event_vocab, device, 1.0))
                    positive_score = torch.diag(logits)[[index for index, _, _ in hard_relation]] * args.temperature
                    ranking = F.relu(args.hard_margin - positive_score + hard_score).mean()
            binary_matching=F.binary_cross_entropy_with_logits(evidence * scale + bias,targets)
            terms=(contrastive,binary_matching,ranking)
            loss=weighted_objective(terms,weights)
            recorder.batch(epoch,start//args.batch_size,terms,scale,bias,batch,relation,hard_relation)
            if args.operation_supervision:
                auxiliary = operation_loss(graph, sequence, cap_rows, ep_rows, field_catalog, static_vocab, event_vocab, device, args.temperature)
                if not torch.isfinite(auxiliary):
                    raise ValueError('nonfinite operation auxiliary loss')
                loss = loss + auxiliary
                operation_losses.append(float(auxiliary.detach()))
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(graph.parameters()) + list(sequence.parameters()), 1.0); optimizer.step(); losses.append(float(loss.detach().cpu()))
        recorder.end_epoch(epoch)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            cap_vectors = encode_cap_vectors(graph, caps, static_vocab, device, args.batch_size); chunk_vectors = encode_chunk_vectors(sequence, episodes, event_vocab, device, args.batch_size)
            val = retrieval(caps, episodes, positives, cap_vectors, chunk_vectors, "val", args.temperature)
            val_rows = relation_rows(pairs, cap_by_id, episode_by_id, "val")
            val_neg = [probability(relation_score(row["capability_id"], row["episode_id"], cap_vectors, chunk_vectors, args.temperature), float(scale.detach()), float(bias.detach())) for row in val_rows if not row["label"]]
            val_threshold = float(np.quantile(val_neg, .95)) if val_neg else .5
            val_evidence = classification(val_rows, cap_vectors, chunk_vectors, val_threshold, float(scale.detach()), float(bias.detach()), args.temperature)[0]
            item = {"epoch": epoch, "updates": len(losses), "loss": float(np.mean(losses)), "val": val, "val_evidence": val_evidence}
            if operation_losses:
                item['operation_auxiliary_loss'] = float(np.mean(operation_losses))
            history.append(item); print(json.dumps(item), flush=True)
            key = (val_evidence["f1"], val.get("recall_at_10", 0.0), val.get("mrr", 0.0))
            if epoch == args.epochs:
                best_key = key; best_state = {"graph": copy.deepcopy(graph.state_dict()), "sequence": copy.deepcopy(sequence.state_dict()), "scale": float(scale.detach()), "bias": float(bias.detach()), "epoch": epoch}
    assert best_state is not None
    graph.load_state_dict(best_state["graph"]); sequence.load_state_dict(best_state["sequence"]); scale.data.fill_(best_state["scale"]); bias.data.fill_(best_state["bias"])
    cap_vectors = encode_cap_vectors(graph, caps, static_vocab, device, args.batch_size); chunk_vectors = encode_chunk_vectors(sequence, episodes, event_vocab, device, args.batch_size)
    val_rows = relation_rows(pairs, cap_by_id, episode_by_id, "val")
    selected_scale, selected_bias = float(scale.detach()), float(bias.detach())
    neg = [probability(relation_score(row["capability_id"], row["episode_id"], cap_vectors, chunk_vectors, args.temperature), selected_scale, selected_bias) for row in val_rows if not row["label"]]
    threshold = float(np.quantile(neg, .95)) if neg else .5
    metrics = {split: {"retrieval": retrieval(caps, episodes, positives, cap_vectors, chunk_vectors, split, args.temperature), "evidence": classification(relation_rows(pairs, cap_by_id, episode_by_id, split), cap_vectors, chunk_vectors, threshold, selected_scale, selected_bias, args.temperature)[0]} for split in (('train', 'val') if args.validation_only else ("train", "val", "test"))}
    _, val_predictions = classification(val_rows, cap_vectors, chunk_vectors, threshold, selected_scale, selected_bias, args.temperature)
    test_predictions = []
    if not args.validation_only:
        _, test_predictions = classification(relation_rows(pairs, cap_by_id, episode_by_id, "test"), cap_vectors, chunk_vectors, threshold, selected_scale, selected_bias, args.temperature)
    args.output_dir.mkdir(parents=True)
    import hashlib
    auxiliary_contract = {'version': 'positive_field_ce_v1', 'fields': ['verb', 'resource', 'subresource'], 'loss': 'mean of three positive-prefix field CEs; additive coefficient 1', 'targets': 'existing verified positive association cards; A train only'} if args.operation_supervision else None
    write_json(args.output_dir / 'training_contract.json', {'version': 'v4_bce_temperature_consistent_v2', 'selection': 'fixed final epoch; training-only inputs; no calibration/evaluation selection', 'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, 'static_features_sha256': hashlib.sha256(args.static_features.read_bytes()).hexdigest() if args.static_features else None, 'bce_score': 'max_chunk(z @ v / temperature)', 'ranking_score': 'unscaled cosine; contrastive logits multiplied by temperature', 'operation_auxiliary': auxiliary_contract, 'test_evaluated': not args.validation_only})
    torch.save({"graph_encoder": graph.state_dict(), "sysdig_encoder": sequence.state_dict(), "evidence_scale": float(scale.detach()), "evidence_bias": float(bias.detach()), "temperature": args.temperature, "score_version": "v4_bce_global_max_chunk_v1", "abstain_threshold": threshold, "static_vocab": static_vocab, "event_vocab": event_vocab, "dim": args.dim, "feature_version": input_feature_version, "prefix_actor_policy":prefix_actor_policy,"sequence_aggregation": "max_over_nonoverlapping_32_event_chunks", 'static_encoder_version': 'minilm_shared_projection_v1' if static_features is not None else 'token_table_v1', 'operation_auxiliary_version': 'positive_field_ce_v1' if args.operation_supervision else None, 'operation_field_catalog': field_catalog if args.operation_supervision else None,'evidence_head_trained':args.lambda_bce>0,'loss_weights':list(weights)}, args.output_dir / "model.pt")
    variant = "permission-graph-sysdig-dual-encoder-v5-hard-negative" if args.hard_negative_ratio else "permission-graph-sysdig-dual-encoder-v4"
    write_json(args.output_dir / "metrics.json", {"model": variant, "encoder_inputs": {"static": "four-node effective permission graph; names/UIDs omitted", "dynamic": "all ordered Sysdig events, chunked at 32; Audit omitted"}, "training": {"objective": "symmetric multi-positive InfoNCE plus balanced pair BCE with max-over-chunks evidence and optional hard-negative margin", "selection": "fixed final epoch; calibration/evaluation absent from this process", "feature_version": input_feature_version + " command-level Kubernetes operation semantics without names or identities", "hard_negative_ratio": args.hard_negative_ratio, "hard_margin": args.hard_margin, "observable_training_relations": len(train_positive), "observable_negative_relations": len(train_negative), "sysdig_observable_episodes": len(episodes)}, "best_validation_epoch": best_state["epoch"], "abstain_threshold": threshold, "metrics": metrics, "history": history})
    write_json(args.output_dir / "association_predictions.json", {"validation": val_predictions, "test": test_predictions})
    recorder.close()


if __name__ == "__main__": main()
