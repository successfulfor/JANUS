#!/usr/bin/env python3
"""Fit an A deployment operating point from validation pairs, never test pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train_association import PermissionGraphEncoder, SysdigSequenceEncoder, rows
from train_association_v4 import encode_cap_vectors, encode_chunk_vectors


def cutoff(logits: np.ndarray, labels: np.ndarray) -> float:
    positive, negative = logits[labels == 1], logits[labels == 0]
    if not len(positive) or not len(negative):
        raise ValueError("both positive and negative validation pairs are required")
    if negative.max() < positive.min():
        return float((negative.max() + positive.min()) / 2)
    order = np.argsort(-logits, kind="stable")
    values, truth = logits[order], labels[order]
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values) - 1]
    tp = np.cumsum(truth)[ends]
    fp = ends + 1 - tp
    fn = truth.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return float(values[ends[int(np.argmax(f1))]])


def evaluate(logits: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    pred = logits >= threshold
    tp = int(np.sum((labels == 1) & pred))
    fp = int(np.sum((labels == 0) & pred))
    fn = int(np.sum((labels == 1) & ~pred))
    return {"pairs": len(labels), "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--validation-only', action='store_true', help='do not encode or evaluate held-out test pairs')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f"refusing to overwrite: {args.output}")
    state = torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=False)
    pair_report=json.loads((args.pair_dir/'dataset_report.json').read_text())
    if pair_report.get('prefix_actor_policy','mapped_source_v1')!=state.get('prefix_actor_policy','mapped_source_v1'):
        raise ValueError('calibration prefixes and trained A actor policies differ')
    torch.set_num_threads(1)
    from semantic_static_encoder import graph_from_state
    graph = graph_from_state(state).eval()
    sequence = SysdigSequenceEncoder(len(state["event_vocab"]), state["dim"]).eval()
    graph.load_state_dict(state["graph_encoder"])
    sequence.load_state_dict(state["sysdig_encoder"])
    caps = list(rows(args.pair_dir / "capabilities.jsonl"))
    splits = {'val'} if args.validation_only else {'val', 'test'}
    caps = [row for row in caps if row['split'] in splits]
    episodes = [row for row in rows(args.pair_dir / "episodes.jsonl") if row["split"] in splits]
    episode_ids = {row["episode_id"] for row in episodes}
    pairs = [row for row in rows(args.pair_dir / "pairs.jsonl") if row["episode_id"] in episode_ids]
    z = encode_cap_vectors(graph, caps, state["static_vocab"], torch.device("cpu"), 128)
    v = encode_chunk_vectors(sequence, episodes, state["event_vocab"], torch.device("cpu"), 128)
    scale, bias, temperature = (float(state[key]) for key in ("evidence_scale", "evidence_bias", "temperature"))
    logits = np.asarray([float((v[row["episode_id"]] @ z[row["capability_id"]]).max())
                         / temperature * scale + bias for row in pairs], dtype=np.float64)
    labels = np.asarray([row["label"] for row in pairs], dtype=np.int8)
    validation_ids = {row["episode_id"] for row in episodes if row["split"] == "val"}
    val_mask = np.asarray([row["episode_id"] in validation_ids for row in pairs])
    threshold = cutoff(logits[val_mask], labels[val_mask])
    by_round = {}
    for round_id in sorted({row["episode_id"].split("-", 2)[1] for row in pairs if row["episode_id"] in validation_ids}):
        held = np.asarray([row["episode_id"].split("-", 2)[1] == round_id for row in pairs]) & val_mask
        remaining = val_mask & ~held
        if not np.any(held) or not np.any(remaining):
            continue
        by_round[round_id] = evaluate(logits[held], labels[held], cutoff(logits[remaining], labels[remaining]))
    report = json.loads((args.pair_dir / "dataset_report.json").read_text())
    output = {
        "version": "validation_logit_operating_point_v1",
        "model_sha256": hashlib.sha256((args.model_dir / "model.pt").read_bytes()).hexdigest(),
        "pair_dataset_report_sha256": hashlib.sha256((args.pair_dir / "dataset_report.json").read_bytes()).hexdigest(),
        "logit_threshold": threshold,
        "operational_score": "sigmoid(BCE_logit - validation_logit_threshold); monotonic post-hoc deployment score, not the original BCE probability",
        "validation": evaluate(logits[val_mask], labels[val_mask], threshold),
        "test_at_frozen_validation_threshold": None if args.validation_only else evaluate(logits[~val_mask], labels[~val_mask], threshold),
        "test_evaluated": not args.validation_only,
        "validation_round_holdout": by_round,
        "validation_score_gap": float(logits[val_mask & (labels == 1)].min() - logits[val_mask & (labels == 0)].max()),
        "positive_coverage": report.get("positive_coverage"),
        "scope": "validation-only operating point; training weights and test data untouched",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: output[key] for key in ("logit_threshold", "validation", "test_at_frozen_validation_threshold", "validation_round_holdout", "validation_score_gap")}, sort_keys=True))


if __name__ == "__main__":
    assert cutoff(np.array([2., 3., 0., 1.]), np.array([1, 1, 0, 0])) == 1.5
    main()
