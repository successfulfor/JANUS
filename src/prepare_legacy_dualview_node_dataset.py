#!/usr/bin/env python3
"""Import a read-only historical Sysdig batch for node-level detection."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from run_provenance_detection import object_for


def rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, sort_keys=True) + "\n")


def split_for_round(index: int) -> str:
    if 1 <= index <= 10:
        return "train"
    if 11 <= index <= 13:
        return "val"
    if 14 <= index <= 18:
        return "test"
    raise ValueError(f"unexpected round index: {index}")


def hit_intervals(timestamp: int, intervals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in intervals if int(item["start_ts_ns"]) <= timestamp <= int(item["end_ts_ns"])]


def placeholder_card() -> dict[str, Any]:
    """A sentinel required by the existing runtime-only reader, never a permission claim."""
    return {
        "workload": {"kind": "Unknown", "namespace": "unknown", "name": "legacy"},
        "subject": {"kind": "Unknown", "namespace": "unknown", "name": "legacy"},
        "operation": {"api_group": "unknown", "verb": "unknown", "resource": "unknown", "subresource": "", "scope": "unknown"},
        "evidence_path": {"role": "unknown"},
        "risk": {"type": "legacy_runtime_only", "level": "unknown"},
    }


def convert(source_root: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise ValueError(f"refusing to overwrite: {output}")
    rounds = [source_root / f"benign_round_{index}" for index in range(1, 19)]
    missing = [str(item) for item in rounds if not (item / "sysdig_events.json").is_file()]
    if missing:
        raise ValueError("missing historical Sysdig logs: " + ", ".join(missing))
    output.mkdir(parents=True)
    truth: list[dict[str, Any]] = []
    executions: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for index, round_dir in enumerate(rounds, 1):
        execution_id = f"legacy_dualview_round_{index:02d}"
        intervals = [item for item in rows(round_dir / "attack_execution_manifest.jsonl") if item.get("status") == "completed" and item.get("label") == "malicious"]
        work = output / "rep_1" / execution_id
        work.mkdir(parents=True)
        (work / "sysdig_events.json").symlink_to(round_dir / "sysdig_events.json")
        (work / "attack_execution_manifest.jsonl").symlink_to(round_dir / "attack_execution_manifest.jsonl")
        for name in ("rbac_snapshot.json", "final_rbac_snapshot.json", "audit_events.jsonl", "metadata.env"):
            source = round_dir / name
            if source.is_file():
                (work / name).symlink_to(source)
        (work / "risk_card.json").write_text(json.dumps(placeholder_card(), indent=2) + "\n", encoding="utf-8")
        split = split_for_round(index)
        executions.append({
            "execution_id": execution_id, "status": "completed", "split": split,
            "scenario": "legacy_dualview_interleaved", "augmentation": "legacy", "augmentation_group": execution_id,
            "behavior_label": "malicious" if intervals else "benign", "legacy_runtime_only": True,
            "source_round": str(round_dir), "attack_intervals": intervals,
        })
        nodes: dict[str, dict[str, str]] = {}
        support: dict[str, list[str]] = {}
        stages: dict[str, set[str]] = {}
        process_by_thread: dict[str, str] = {}
        for line, raw in enumerate(rows(round_dir / "sysdig_events.json"), 1):
            counts["raw_events"] += 1
            mapped = object_for(raw, execution_id, line, process_by_thread)
            if mapped is None:
                continue
            counts["core_graph_events"] += 1
            left, right, _ = mapped
            nodes[left["id"]] = left; nodes[right["id"]] = right
            matches = hit_intervals(int(raw.get("evt.outputtime") or 0), intervals)
            if matches:
                event_id = f"{execution_id}:{line}"
                for node in (left, right):
                    support.setdefault(node["id"], []).append(event_id)
                    stages.setdefault(node["id"], set()).update(f"{item.get('attack_id')}:{item.get('stage')}" for item in matches)
        for node_id, node in sorted(nodes.items()):
            label = int(node_id in support)
            counts["positive_nodes" if label else "negative_nodes"] += 1
            truth.append({
                "execution_id": execution_id, "node_id": node_id, "node_type": node["type"], "label": label,
                "ground_truth_source": "legacy_attack_execution_manifest_stage_window",
                "support_event_ids": support.get(node_id, []), "attack_stages": sorted(stages.get(node_id, set())),
                "source_round": round_dir.name,
            })
        counts["executions"] += 1; counts[f"{split}_executions"] += 1; counts["attack_intervals"] += len(intervals)
    write_jsonl(output / "executions.jsonl", executions)
    write_jsonl(output / "node_ground_truth.jsonl", truth)
    manifest = {
        "schema_version": "legacy-dualview-node-v1", "source_root": str(source_root.resolve()),
        "raw_logs": "read-only symlinks; no raw Sysdig log is duplicated or modified",
        "detector_scope": "runtime_only", "splits": "rounds 1-10 train, 11-13 val, 14-18 test",
        "node_schema": "actor/resource/net_target nodes and CLONE/EXECUTE/OPEN/CONNECT edges",
        "ground_truth_policy": "positive if an endpoint participates in a mapped causal edge inside a completed malicious stage window",
        "ground_truth_limit": "stage-window-derived GT: historical attack_nodes.jsonl is empty and there are no in-container phase markers",
        "static_context": "RBAC/Audit snapshots are linked for later replay; placeholder risk cards are runtime-reader compatibility only and must not be used for permission-aware results",
        **dict(counts),
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.source_root, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
