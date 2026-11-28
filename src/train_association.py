#!/usr/bin/env python3
"""Train the primary permission-graph to Sysdig-sequence association model.

The static input is the four-node effective-permission path emitted by the
static analyser (Workload -> Subject -> Role -> Resource, with USES,
BOUND_TO and ALLOWS).  The dynamic input is *only* the ordered Sysdig support
sequence.  Audit records are deliberately absent from both encoders: they are
used upstream only to verify the controlled positive relation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def clean(value: Any, default: str = "") -> str:
    value = str(value or "").strip().lower()
    return value or default


def rows(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def static_tokens(capability: Dict[str, Any]) -> List[str]:
    """Canonical graph attributes, excluding Role/Binding/Pod names and UIDs."""
    op = capability.get("operation") or {}
    scope = op.get("scope") or {}
    path = (capability.get("backing_paths") or [{}])[0]
    role = path.get("role") or {}
    workload = path.get("workload") or {}
    result = [
        "node:workload", "node:subject", "node:role", "node:resource",
        "edge:uses", "edge:bound_to", "edge:allows",
        "workload_kind=" + clean(workload.get("kind"), "unknown"),
        "subject_kind=" + clean((capability.get("subject") or {}).get("kind"), "unknown"),
        "role_kind=" + clean(role.get("kind"), "unknown"),
        "verb=" + clean(op.get("verb"), "unknown"),
        "api_group=" + clean(op.get("api_group"), "core"),
        "resource=" + clean(op.get("resource"), "unknown"),
        "subresource=" + clean(op.get("subresource"), "none"),
        "scope=" + clean(scope.get("type"), "unknown"),
    ]
    result += ["risk_type=" + clean(x) for x in capability.get("risk_types") or []]
    result += ["risk_sink=" + clean(x) for x in capability.get("risk_sinks") or []]
    return result


def event_tokens(event: Dict[str, Any]) -> List[str]:
    tokens = [
        "evt=" + clean(event.get("event_type"), "unknown"),
        "proc=" + clean(event.get("process_family"), "unknown"),
        "result=" + clean(event.get("result"), "unknown"),
        "mapping=" + clean(event.get("mapping_role"), "unknown"),
    ]
    tokens += ["term=" + clean(x) for x in event.get("semantic_terms") or []]
    return tokens


def build_vocab(token_lists: Iterable[Iterable[str]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for values in token_lists:
        counts.update(values)
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        vocab[token] = len(vocab)
    return vocab


def ids(values: Iterable[str], vocab: Dict[str, int]) -> List[int]:
    return [vocab.get(item, 1) for item in values] or [1]


class PermissionGraphEncoder(nn.Module):
    """A small relation-aware message-passing encoder for the fixed 4-node path."""

    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        self.node_type = nn.Embedding(4, dim)
        self.edge_type = nn.Embedding(3, dim)
        self.self_layers = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim)])
        self.msg_layers = nn.ModuleList([nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)])
        self.output = nn.Linear(dim, dim)

    def forward(self, token_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        graph_attributes = self.embedding(token_ids, offsets)
        batch = graph_attributes.shape[0]
        device = graph_attributes.device
        h = graph_attributes[:, None, :] + self.node_type(torch.arange(4, device=device))[None, :, :]
        # Edges are USES 0->1, BOUND_TO 1->2, ALLOWS 2->3.  Relation vectors
        # make the same node attributes contribute differently by edge role.
        edges = ((0, 1, 0), (1, 2, 1), (2, 3, 2))
        for self_layer, msg_layer in zip(self.self_layers, self.msg_layers):
            incoming = torch.zeros_like(h)
            for source, target, relation in edges:
                message = h[:, source, :] + self.edge_type.weight[relation]
                incoming[:, target, :] += msg_layer(message)
                incoming[:, source, :] += msg_layer(h[:, target, :] + self.edge_type.weight[relation])
            h = F.gelu(self_layer(h) + incoming / 2.0)
        return F.normalize(self.output(h.mean(dim=1)), dim=-1)


class SysdigSequenceEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        self.position = nn.Embedding(33, dim)
        self.gru = nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(dim, 1)
        self.output = nn.Linear(dim, dim)

    def forward(self, values: torch.Tensor, offsets: torch.Tensor, lengths: torch.Tensor, return_events: bool = False) -> Any:
        # values/offsets contain one bag per (batch,event); padding is a bag
        # containing <pad>, subsequently masked before temporal pooling.
        batch, width = lengths.shape[0], 32
        events = self.embedding(values, offsets).reshape(batch, width, -1)
        events = events + self.position(torch.arange(width, device=events.device))[None, :, :]
        encoded, _ = self.gru(events)
        mask = torch.arange(width, device=events.device)[None, :] < lengths[:, None]
        weights = self.attention(encoded).squeeze(-1).masked_fill(~mask, -1e9)
        weights = torch.softmax(weights, dim=1)
        pooled = (encoded * weights[:, :, None]).sum(dim=1)
        result = F.normalize(self.output(pooled), dim=-1)
        return (result, F.normalize(encoded, dim=-1), mask, weights) if return_events else result


def unit_tokens(capability: Dict[str, Any]) -> List[str]:
    op = capability.get("operation") or {}; scope = op.get("scope") or {}
    return ["verb=" + clean(op.get("verb"), "unknown"), "api_group=" + clean(op.get("api_group"), "core"), "resource=" + clean(op.get("resource"), "unknown"), "subresource=" + clean(op.get("subresource"), "none"), "scope=" + clean(scope.get("type"), "unknown"), "risk_type=" + clean((capability.get("risk_types") or ["unknown"])[0])]


def local_evidence(graph: PermissionGraphEncoder, sequence: SysdigSequenceEncoder, caps: Sequence[Dict[str, Any]], episodes: Sequence[Dict[str, Any]], vocab: Dict[str, int], event_vocab: Dict[str, int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    values, offsets, lengths = sequence_batch(episodes, event_vocab, device)
    _, events, mask, _ = sequence(values, offsets, lengths, return_events=True)
    packed: List[int] = []; unit_offsets: List[int] = []
    for cap in caps:
        for token in unit_tokens(cap): unit_offsets.append(len(packed)); packed += ids([token], vocab)
    units = F.normalize(graph.embedding(torch.tensor(packed, device=device), torch.tensor(unit_offsets, device=device)).reshape(len(caps), 6, -1), dim=-1)
    similarity = torch.einsum("bud,bld->bul", units, events).masked_fill(~mask[:, None, :], -1e9)
    support = torch.softmax(similarity.max(dim=1).values.masked_fill(~mask, -1e9), dim=1)
    return similarity.max(dim=2).values.mean(dim=1), support


def evidence_probability(global_score: torch.Tensor, local_score: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Use the same evidence formula during calibration and inference."""
    return torch.sigmoid(((global_score + local_score) / 2) * scale + bias)


def graph_batch(samples: Sequence[Dict[str, Any]], vocab: Dict[str, int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    packed: List[int] = []
    offsets: List[int] = []
    for sample in samples:
        offsets.append(len(packed))
        packed += ids(static_tokens(sample), vocab)
    return torch.tensor(packed, device=device), torch.tensor(offsets, device=device)


def sequence_batch(samples: Sequence[Dict[str, Any]], vocab: Dict[str, int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    packed: List[int] = []
    offsets: List[int] = []
    lengths: List[int] = []
    for sample in samples:
        events = sorted(sample.get("sysdig_support") or [], key=lambda x: (int(x.get("ts_ns") or 0), int(x.get("raw_line_number") or 0)))[:32]
        lengths.append(max(1, len(events)))
        for event in events:
            offsets.append(len(packed))
            packed += ids(event_tokens(event), vocab)
        for _ in range(32 - len(events)):
            offsets.append(len(packed)); packed.append(0)
    return (torch.tensor(packed, device=device), torch.tensor(offsets, device=device), torch.tensor(lengths, device=device))


def encode_all(model_g: nn.Module, model_s: nn.Module, capabilities: Sequence[Dict[str, Any]], episodes: Sequence[Dict[str, Any]], static_vocab: Dict[str, int], event_vocab: Dict[str, int], device: torch.device, batch_size: int) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    model_g.eval(); model_s.eval()
    cap_result: Dict[str, np.ndarray] = {}
    episode_result: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(capabilities), batch_size):
            chunk = capabilities[start:start + batch_size]
            x, o = graph_batch(chunk, static_vocab, device)
            vectors = model_g(x, o).cpu().numpy()
            cap_result.update({row["capability_id"]: vector for row, vector in zip(chunk, vectors)})
        for start in range(0, len(episodes), batch_size):
            chunk = episodes[start:start + batch_size]
            x, o, l = sequence_batch(chunk, event_vocab, device)
            vectors = model_s(x, o, l).cpu().numpy()
            episode_result.update({row["episode_id"]: vector for row, vector in zip(chunk, vectors)})
    return cap_result, episode_result


def retrieval_metrics(capabilities: Sequence[Dict[str, Any]], episodes: Sequence[Dict[str, Any]], positives: Dict[str, set[str]], cap_vectors: Dict[str, np.ndarray], ep_vectors: Dict[str, np.ndarray], split: str) -> Dict[str, Any]:
    caps = [row for row in capabilities if row.get("split") == split and row["capability_id"] in positives]
    eps = [row for row in episodes if row.get("split") == split and row["episode_id"] in ep_vectors]
    if not caps or not eps:
        return {"queries": len(caps), "candidates": len(eps)}
    candidates = np.stack([ep_vectors[row["episode_id"]] for row in eps])
    ids_ = [row["episode_id"] for row in eps]
    ranks = []
    for cap in caps:
        scores = candidates @ cap_vectors[cap["capability_id"]]
        order = np.argsort(-scores)
        matching = positives[cap["capability_id"]]
        rank = min(index + 1 for index, value in enumerate(order) if ids_[value] in matching)
        ranks.append(rank)
    return {"queries": len(caps), "candidates": len(eps), "mrr": float(np.mean([1.0 / x for x in ranks])), "recall_at_1": float(np.mean([x <= 1 for x in ranks])), "recall_at_5": float(np.mean([x <= 5 for x in ranks])), "recall_at_10": float(np.mean([x <= 10 for x in ranks])), "median_rank": float(np.median(ranks))}


def evidence_metrics(relations: Sequence[Tuple[str, str, int]], cap_vectors: Dict[str, np.ndarray], ep_vectors: Dict[str, np.ndarray]) -> Dict[str, Any]:
    if not relations: return {"pairs": 0}
    truth = np.array([label for _, _, label in relations])
    score = np.array([float(cap_vectors[cap] @ ep_vectors[episode]) for cap, episode, _ in relations])
    predicted = score >= 0.0
    tp = int(np.sum((truth == 1) & predicted)); fp = int(np.sum((truth == 0) & predicted)); fn = int(np.sum((truth == 1) & ~predicted))
    return {"pairs": len(relations), "positive": int(truth.sum()), "precision_at_zero": tp / max(1, tp + fp), "recall_at_zero": tp / max(1, tp + fn)}


def multi_positive_nce(logits: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
    """InfoNCE that permits one capability to match several executions."""
    masked = logits.masked_fill(~positive, float("-inf"))
    forward = -(torch.logsumexp(masked, dim=1) - torch.logsumexp(logits, dim=1)).mean()
    backward = -(torch.logsumexp(masked, dim=0) - torch.logsumexp(logits, dim=0)).mean()
    return (forward + backward) / 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.12)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output directory: {args.output_dir}")
    seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    caps = list(rows(args.pair_dir / "capabilities.jsonl"))
    episodes = [row for row in rows(args.pair_dir / "episodes.jsonl") if row.get("sysdig_support")]
    episode_by_id = {row["episode_id"]: row for row in episodes}
    pairs = list(rows(args.pair_dir / "pairs.jsonl"))
    positives: Dict[str, set[str]] = defaultdict(set)
    for row in pairs:
        if int(row.get("label", 0)) == 1 and row.get("episode_id") in episode_by_id:
            positives[row["capability_id"]].add(row["episode_id"])
    cap_by_id = {row["capability_id"]: row for row in caps}
    train_relations = [(cap_id, ep_id) for cap_id, ep_ids in positives.items() for ep_id in ep_ids if cap_by_id[cap_id].get("split") == "train" and episode_by_id[ep_id].get("split") == "train"]
    train_negative = [(row["capability_id"], row["episode_id"]) for row in pairs if int(row.get("label", 0)) == 0 and cap_by_id.get(row["capability_id"], {}).get("split") == "train" and row.get("episode_id") in episode_by_id and episode_by_id[row["episode_id"]].get("split") == "train"]
    if not train_relations:
        raise SystemExit("no Sysdig-observable training positives; inspect collection coverage")
    if not train_negative:
        raise SystemExit("no Sysdig-observable training negatives; collect dormant controls or cross-capability windows")
    static_vocab = build_vocab(static_tokens(cap_by_id[cap]) for cap, _ in train_relations)
    event_vocab = build_vocab(event_tokens(event) for _, ep in train_relations for event in episode_by_id[ep].get("sysdig_support") or [])
    graph_encoder = PermissionGraphEncoder(len(static_vocab), args.dim).to(device)
    sysdig_encoder = SysdigSequenceEncoder(len(event_vocab), args.dim).to(device)
    evidence_scale = nn.Parameter(torch.tensor(10.0, device=device)); evidence_bias = nn.Parameter(torch.tensor(0.0, device=device))
    optimizer = torch.optim.AdamW(list(graph_encoder.parameters()) + list(sysdig_encoder.parameters()) + [evidence_scale, evidence_bias], lr=args.learning_rate, weight_decay=1e-4)
    history = []
    for epoch in range(1, args.epochs + 1):
        graph_encoder.train(); sysdig_encoder.train(); random.shuffle(train_relations)
        losses = []
        for start in range(0, len(train_relations), args.batch_size):
            batch = train_relations[start:start + args.batch_size]
            cap_rows = [cap_by_id[cap] for cap, _ in batch]
            ep_rows = [episode_by_id[ep] for _, ep in batch]
            gx, go = graph_batch(cap_rows, static_vocab, device)
            sx, so, sl = sequence_batch(ep_rows, event_vocab, device)
            g = graph_encoder(gx, go); s = sysdig_encoder(sx, so, sl)
            logits = (g @ s.T) / args.temperature
            positive = torch.tensor(
                [[ep in positives[cap] for _, ep in batch] for cap, _ in batch],
                dtype=torch.bool, device=device,
            )
            contrastive = multi_positive_nce(logits, positive)
            negatives = random.sample(train_negative, min(len(batch), len(train_negative)))
            evidence_batch = batch + negatives
            ex, eo = graph_batch([cap_by_id[cap] for cap, _ in evidence_batch], static_vocab, device)
            sx2, so2, sl2 = sequence_batch([episode_by_id[ep] for _, ep in evidence_batch], event_vocab, device)
            evidence_global = (graph_encoder(ex, eo) * sysdig_encoder(sx2, so2, sl2)).sum(dim=1)
            evidence_local, _ = local_evidence(graph_encoder, sysdig_encoder, [cap_by_id[cap] for cap, _ in evidence_batch], [episode_by_id[ep] for _, ep in evidence_batch], static_vocab, event_vocab, device)
            evidence_logits = ((evidence_global + evidence_local) / 2) * evidence_scale + evidence_bias
            targets = torch.tensor([1.0] * len(batch) + [0.0] * len(negatives), device=device)
            evidence = F.binary_cross_entropy_with_logits(evidence_logits, targets)
            loss = contrastive + evidence
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(graph_encoder.parameters()) + list(sysdig_encoder.parameters()), 1.0); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            cap_vec, ep_vec = encode_all(graph_encoder, sysdig_encoder, caps, episodes, static_vocab, event_vocab, device, args.batch_size)
            item = {"epoch": epoch, "loss": float(np.mean(losses)), "val": retrieval_metrics(caps, episodes, positives, cap_vec, ep_vec, "val")}
            history.append(item); print(json.dumps(item, ensure_ascii=False))
    cap_vec, ep_vec = encode_all(graph_encoder, sysdig_encoder, caps, episodes, static_vocab, event_vocab, device, args.batch_size)
    metrics = {split: {"retrieval": retrieval_metrics(caps, episodes, positives, cap_vec, ep_vec, split), "evidence": evidence_metrics([(row["capability_id"], row["episode_id"], int(row.get("label", 0))) for row in pairs if cap_by_id.get(row["capability_id"], {}).get("split") == split and row.get("episode_id") in episode_by_id and episode_by_id[row["episode_id"]].get("split") == split], cap_vec, ep_vec)} for split in ("train", "val", "test")}
    val_negative = [row for row in pairs if int(row.get("label", 0)) == 0 and cap_by_id.get(row["capability_id"], {}).get("split") == "val" and row.get("episode_id") in episode_by_id]
    with torch.no_grad():
        negative_scores = []
        for start in range(0, len(val_negative), args.batch_size):
            chunk = val_negative[start:start + args.batch_size]
            chunk_caps = [cap_by_id[row["capability_id"]] for row in chunk]
            chunk_episodes = [episode_by_id[row["episode_id"]] for row in chunk]
            gx, go = graph_batch(chunk_caps, static_vocab, device); sx, so, sl = sequence_batch(chunk_episodes, event_vocab, device)
            global_score = (graph_encoder(gx, go) * sysdig_encoder(sx, so, sl)).sum(dim=1)
            local_score, _ = local_evidence(graph_encoder, sysdig_encoder, chunk_caps, chunk_episodes, static_vocab, event_vocab, device)
            negative_scores.extend(evidence_probability(global_score, local_score, evidence_scale, evidence_bias).cpu().tolist())
    abstain_threshold = float(np.quantile(negative_scores, .95)) if negative_scores else .5
    predictions = []
    graph_encoder.eval(); sysdig_encoder.eval()
    with torch.no_grad():
        for row in pairs:
            cap, ep = cap_by_id.get(row["capability_id"]), episode_by_id.get(row.get("episode_id"))
            if not cap or not ep or cap.get("split") not in {"val", "test"}: continue
            local, support = local_evidence(graph_encoder, sysdig_encoder, [cap], [ep], static_vocab, event_vocab, device)
            global_score = float(cap_vec[cap["capability_id"]] @ ep_vec[ep["episode_id"]])
            probability = float(evidence_probability(torch.tensor(global_score, device=device), local[0], evidence_scale, evidence_bias).cpu())
            count = min(32, len(ep.get("sysdig_support") or []))
            predictions.append({"capability_id": cap["capability_id"], "episode_id": ep["episode_id"], "evidence_probability": probability, "association": probability >= abstain_threshold, "support_weights": support[0, :count].cpu().tolist()})
    args.output_dir.mkdir(parents=True)
    torch.save({"graph_encoder": graph_encoder.state_dict(), "sysdig_encoder": sysdig_encoder.state_dict(), "evidence_scale": float(evidence_scale.detach()), "evidence_bias": float(evidence_bias.detach()), "abstain_threshold": abstain_threshold, "static_vocab": static_vocab, "event_vocab": event_vocab, "dim": args.dim}, args.output_dir / "model.pt")
    write_json(args.output_dir / "metrics.json", {"model": "permission-graph-sysdig-dual-encoder-v1", "encoder_inputs": {"static": "four-node effective permission graph; names/UIDs omitted", "dynamic": "ordered Sysdig support sequence; Audit omitted"}, "training": {"objective": "symmetric multi-positive InfoNCE plus fine-grained evidence BCE over audit-verified graph-Sysdig relations", "observable_training_relations": len(train_relations), "observable_negative_relations": len(train_negative), "sysdig_observable_episodes": len(episodes)}, "abstain_threshold": abstain_threshold, "metrics": metrics, "history": history})
    write_json(args.output_dir / "association_predictions.json", predictions)
    write_json(args.output_dir / "dataset_coverage.json", {"capabilities": len(caps), "positive_capabilities_with_sysdig": len(positives), "episodes_with_sysdig": len(episodes), "positive_relations_with_sysdig": sum(map(len, positives.values())), "excluded_positive_relations_without_sysdig": sum(1 for row in pairs if int(row.get("label", 0)) == 1 and row.get("episode_id") not in episode_by_id)})


if __name__ == "__main__":
    main()
