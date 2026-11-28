#!/usr/bin/env python3
"""Build auditable stage-level static-card/Sysdig node-detection inputs."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from run_provenance_detection import object_for
from static_analysis import temporal


def rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip(): yield json.loads(line)


def write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for value in values: handle.write(json.dumps(value, sort_keys=True) + "\n")


def split(index: int) -> str:
    return "train" if index <= 10 else "val" if index <= 13 else "test"


def snapshot(rbac_path: Path, pods_path: Path) -> dict[str, Any]:
    resources = {name: {"items": []} for name in ("roles", "clusterroles", "rolebindings", "clusterrolebindings", "pods", "deployments")}
    names = {"Role": "roles", "ClusterRole": "clusterroles", "RoleBinding": "rolebindings", "ClusterRoleBinding": "clusterrolebindings"}
    for item in json.loads(rbac_path.read_text(encoding="utf-8")).get("items", []):
        key = names.get(item.get("kind"))
        if key: resources[key]["items"].append(item)
    for item in json.loads(pods_path.read_text(encoding="utf-8")).get("items", []):
        if item.get("kind") == "Pod": resources["pods"]["items"].append(item)
    return {"resources": resources}


def ns(value: str) -> int:
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1_000_000_000)


def audit_operations(path: Path, start: int, end: int) -> set[tuple[str, str, str]]:
    result = set()
    for event in rows(path):
        if event.get("stage") != "ResponseComplete" or not event.get("stageTimestamp"):
            continue
        timestamp = ns(str(event["stageTimestamp"]))
        if not start <= timestamp <= end or int((event.get("responseStatus") or {}).get("code") or 0) >= 300:
            continue
        ref = event.get("objectRef") or {}
        result.add((str(event.get("verb") or ""), str(ref.get("resource") or ""), str(ref.get("subresource") or "")))
    return result


def choose_card(before: dict[str, Any], after: dict[str, Any], operations: set[tuple[str, str, str]]) -> tuple[dict[str, Any] | None, str]:
    cards = temporal(before, after)
    new = [card for card in cards if card.get("temporal_state") == "newly_granted"]
    if new: return new[0], "newly_granted_permission"
    matching = [card for card in cards if (str(card["operation"]["verb"]), str(card["operation"]["resource"]), str(card["operation"]["subresource"])) in operations]
    return (matching[0], "audit_operation_matched_permission") if matching else (None, "no_verified_permission_card")


def segment(root: Path, label: str, attack_id: str, stage: str) -> Path | None:
    values = list((root / "sysdig_segments").glob(f"*_stage_{label}_a{attack_id}_s{stage}.json"))
    return values[0] if len(values) == 1 else None


def build(source: Path, output: Path) -> dict[str, Any]:
    if output.exists(): raise ValueError(f"refusing to overwrite: {output}")
    output.mkdir(parents=True)
    executions: list[dict[str, Any]] = []; truth: list[dict[str, Any]] = []; skipped: list[dict[str, str]] = []; counts: Counter[str] = Counter()
    for round_index in range(1, 19):
        round_dir = source / f"benign_round_{round_index}"
        audit = round_dir / "audit_events.jsonl"
        for item in rows(round_dir / "state_transition_manifest.jsonl"):
            label = str(item.get("label")); attack_id = str(item.get("attack_id")); stage = str(item.get("stage")); start, end = int(item["start_ts_ns"]), int(item["end_ts_ns"])
            sysdig = segment(round_dir, label, attack_id, stage)
            if not sysdig:
                skipped.append({"transition_id": str(item.get("transition_id")), "reason": "missing_or_ambiguous_sysdig_stage_segment"}); continue
            before = snapshot(Path(item["before_rbac"]), Path(item["before_pods"])); after = snapshot(Path(item["after_rbac"]), Path(item["after_pods"]))
            card, reason = choose_card(before, after, audit_operations(audit, start, end))
            if not card:
                skipped.append({"transition_id": str(item.get("transition_id")), "reason": reason}); continue
            execution_id = f"legacy_stage_r{round_index:02d}_{item['transition_id']}"
            work = output / "rep_1" / execution_id; work.mkdir(parents=True)
            (work / "sysdig_events.json").symlink_to(sysdig); (work / "risk_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
            malicious = label == "malicious"; process_by_thread: dict[str, str] = {}; nodes: dict[str, dict[str, str]] = {}; support: dict[str, list[str]] = {}
            for line, raw in enumerate(rows(sysdig), 1):
                mapped = object_for(raw, execution_id, line, process_by_thread)
                if not mapped: continue
                left, right, _ = mapped; nodes[left["id"]] = left; nodes[right["id"]] = right
                if malicious and start <= int(raw.get("evt.outputtime") or 0) <= end:
                    for node in (left, right): support.setdefault(node["id"], []).append(f"{execution_id}:{line}")
            if not nodes:
                skipped.append({"transition_id": str(item.get("transition_id")), "reason": "no_core_graph_events"}); continue
            executions.append({"execution_id": execution_id, "status": "completed", "split": split(round_index), "scenario": "legacy_stage", "augmentation": "legacy", "augmentation_group": f"round_{round_index}", "behavior_label": "malicious" if malicious else "benign", "card_provenance": reason, "source_transition": item["transition_id"]})
            for node_id, node in nodes.items(): truth.append({"execution_id": execution_id, "node_id": node_id, "node_type": node["type"], "label": int(node_id in support), "ground_truth_source": "legacy_stage_window", "support_event_ids": support.get(node_id, [])})
            counts["malicious_executions" if malicious else "benign_executions"] += 1; counts[f"{split(round_index)}_executions"] += 1; counts["positive_nodes"] += len(support); counts["executions"] += 1
    write_jsonl(output / "executions.jsonl", executions); write_jsonl(output / "node_ground_truth.jsonl", truth)
    report = {"source": str(source.resolve()), "detector_scope": "permission-aware stage-level evaluation", "ground_truth_policy": "mapped causal-edge endpoints within a malicious controlled stage", "card_policy": "newly-granted effective permission, otherwise exact Audit operation match", "skipped": skipped, **dict(counts)}
    (output / "dataset_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("source", type=Path); parser.add_argument("output", type=Path); args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), ensure_ascii=False))


if __name__ == "__main__": main()
