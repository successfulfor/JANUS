#!/usr/bin/env python3
"""Export controlled permission-chain runs to the graph--Sysdig retriever schema.

Audit anchors verify a pair during collection, but Audit fields are deliberately
not exported to either encoder input.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator


def rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as out:
        for value in values:
            out.write(json.dumps(value, sort_keys=True) + "\n")


def family(name: str) -> str:
    name = name.lower()
    if "kubectl" in name: return "kubectl"
    if name in {"sh", "bash", "dash"}: return "shell"
    if name in {"head", "cat", "grep"}: return "reader"
    if "curl" in name or "wget" in name: return "http_client"
    return name.split(":", 1)[0] or "unknown"


COMMAND_RESOURCES = {
    "certificate signing request": "certificatesigningrequests",
    "certificatesigningrequest": "certificatesigningrequests",
    "certificatesigningrequests": "certificatesigningrequests",
    "deployment": "deployments", "deployments": "deployments",
    "namespace": "namespaces", "namespaces": "namespaces",
    "node": "nodes", "nodes": "nodes",
    "persistentvolume": "persistentvolumes", "persistentvolumes": "persistentvolumes",
    "pod": "pods", "pods": "pods",
    "rolebinding": "rolebindings", "rolebindings": "rolebindings",
    "role": "roles", "roles": "roles",
    "secret": "secrets", "secrets": "secrets",
    "serviceaccount": "serviceaccounts", "serviceaccounts": "serviceaccounts",
    "validatingwebhookconfiguration": "validatingwebhookconfigurations",
    "validatingwebhookconfigurations": "validatingwebhookconfigurations",
}
COMMAND_VERBS = ("create", "delete", "exec", "get", "impersonate", "list", "patch", "update", "watch")
HTTP_VERBS = {"post": "create", "put": "update", "delete": "delete", "patch": "patch", "get": "get"}
SUBRESOURCES = {"exec", "proxy", "token"}
RESOURCE_NAMES = set(COMMAND_RESOURCES.values())


def command_terms(info: str) -> list[str]:
    """Keep Kubernetes operation semantics, never object names or identities."""
    if "kubectl" not in info:
        return []
    text = re.sub(r"[^a-z0-9]+", " ", info.lower())
    words = text.split()
    terms: list[str] = []
    for index, word in enumerate(words):
        if word in COMMAND_VERBS:
            terms.append("cmd_verb=" + word)
            if word == "exec":
                terms.extend(("cmd_resource=pods", "cmd_subresource=exec"))
            if index + 1 < len(words):
                resource = COMMAND_RESOURCES.get(words[index + 1])
                if resource:
                    terms.append("cmd_resource=" + resource)
            # Only the first CLI operation is the request.  In e.g.
            # `create role --verb=get,list,watch`, the latter verbs describe
            # the created Role, not additional requests made by this process.
            break
    return sorted(set(terms))


def api_path_terms(text: str) -> list[str]:
    """Read verb targets from API routes, never from namespaces or object names."""
    terms: list[str] = []
    for value in re.findall(r"/(?:api|apis)/[^\s'\"?]+", text.lower()):
        parts = value.split("?", 1)[0].strip("/").split("/")
        index = 2 if len(parts) > 1 and parts[0] == "api" else 3 if len(parts) > 2 and parts[0] == "apis" else -1
        if index < 0 or index >= len(parts):
            continue
        if parts[index] == "namespaces" and index + 2 < len(parts):
            index += 2
        resource = parts[index] if index < len(parts) else ""
        if resource in RESOURCE_NAMES:
            terms.append("cmd_resource=" + resource)
            if index + 2 < len(parts) and parts[index + 2] in SUBRESOURCES:
                terms.append("cmd_subresource=" + parts[index + 2])
    return terms


def runtime_terms(info: str, proc: str) -> list[str]:
    """Extract identity-free behaviour features from a Sysdig event.

    Only command arguments and generic kernel evidence are retained.  Pod names,
    namespaces, UIDs, and Audit content are deliberately excluded.
    """
    info = info.lower()
    args = re.search(r"\bargs=(.*?)(?=\s+tid=)", info)
    text = args.group(1) if args else ""
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    terms: list[str] = []
    if proc in {"kubectl", "http_client"} or any(word in {"kubectl", "curl", "wget", "https_executor"} for word in words):
        terms.append("api_client")
    if "kubeconfig" in text:
        terms.append("kubeconfig")
    if "serviceaccount/token" in info:
        terms.append("serviceaccount_token_file")
    if any(value in info for value in ("kubernetes.default", "kube-apiserver", "10.96.0.1")):
        terms.append("kubernetes_api_endpoint")
    parent = re.search(r"\bptid=\d+\(([^)]*)\)", info)
    if parent:
        terms.append("parent=" + family(parent.group(1)))
    # Only these syntactic positions describe an API operation.  Looking at
    # arbitrary words would turn a namespace such as pc-secret-... into a
    # fabricated `secrets` resource feature.
    if proc == "kubectl" or "kubectl" in words:
        # A directly executed kubectl has only its arguments in args=.
        # Restrict parsing to those arguments rather than paths/other fields.
        terms += command_terms("kubectl " + text)
        if proc == "kubectl" and re.match(r"^logs(?:\s|\.|$)", text):
            # Keep the existing pods/get vocabulary in both raw and recorded views.
            terms += ["cmd_resource=pods", "cmd_verb=get"]
        if re.search(r"\bcreate(?:\s+|\.)token\b", text):
            terms += ["cmd_resource=serviceaccounts", "cmd_subresource=token"]
    for match in re.finditer(r"(?:--method|--request|-x)\s*(?:=\s*)?['\"]?([a-z]+)", text):
        verb = HTTP_VERBS.get(match.group(1), match.group(1))
        if verb in COMMAND_VERBS:
            terms.append("cmd_verb=" + verb)
    if re.search(r"(?:--as|--impersonate-user)(?:=|\s)", text):
        terms.append("cmd_verb=impersonate")
    if re.search(r"--impersonate-user(?:=|\s).*system:serviceaccount:", text):
        terms.append("cmd_resource=serviceaccounts")
    terms += api_path_terms(text)
    return sorted(set(terms))


def recorded_command_terms(dynamic: dict[str, Any], attrs: list[str]) -> dict[str, Any]:
    """Reparse operation words from recorded command attributes, without Audit.

    Some legacy prepared graphs used a broader parser which interpreted
    kubelet flags, sampling-script names and `docker exec` as RBAC operations.
    This returns a separate feature view; it never edits the recorded edge.
    Missing/truncated arguments cannot be reconstructed by this function.
    """
    args = str(attrs[3]) if len(attrs) == 4 else ""
    executable = str(attrs[2]).rsplit("/", 1)[-1] if len(attrs) == 4 else ""
    proc = family(executable or str(attrs[1] if len(attrs) > 1 else "unknown"))
    parsed = runtime_terms("args=" + args + " tid=0", proc)
    terms = [term for term in dynamic.get("semantic_terms") or []
             if not str(term).startswith("cmd_")]
    terms += [term for term in parsed if term.startswith("cmd_")]
    return {**dynamic, "semantic_terms": terms}


def event(raw: dict[str, Any], line: int, feature_version: str = "v2") -> dict[str, Any]:
    info = str(raw.get("evt.info") or "").lower()
    proc = family(str(raw.get("proc.name") or ""))
    terms = []
    if proc == "kubectl": terms.append("kubernetes_client")
    if "serviceaccount/token" in info: terms.append("serviceaccount_token_file")
    if "kubernetes.default" in info or "kube-apiserver" in info: terms.append("kubernetes_api_endpoint")
    if raw.get("evt.type") in {"connect", "sendto", "recvfrom"}: terms.append("network")
    if feature_version == "v4": terms += command_terms(info)
    if feature_version == "v5": terms += runtime_terms(info, proc)
    return {
        "event_type": str(raw.get("evt.type") or "unknown"),
        "process_family": proc,
        "result": "success" if "res=0" in info else "other",
        "mapping_role": "actor_cgroup",
        "semantic_terms": terms,
        "ts_ns": int(raw.get("evt.outputtime") or 0),
        "raw_line_number": line,
        # Attribution metadata only: the A event encoder deliberately ignores it.
        "pod_uid": str(raw.get("k8s.pod.uid") or ""),
        "container_id": str(raw.get("container.id") or ""),
    }


def owned_card_indices(cards: list[dict[str, Any]], pod_uid: str) -> list[int]:
    """Return cards granted to this observed Pod; unknown ownership abstains."""
    if not pod_uid:
        return []
    return [index for index, card in enumerate(cards)
            if any(str((path.get("workload") or {}).get("uid") or "") == pod_uid
                   for path in (card.get("capability") or {}).get("backing_paths") or [])]


def capability(card: dict[str, Any], scenario: str, split: str, augmentation: str) -> dict[str, Any]:
    op = dict(card["operation"])
    op["scope"] = {"type": op.get("scope") or "unknown"}
    return {
        "capability_id": f"{split}:{scenario}:{augmentation}", "split": split,
        "subject": card["subject"], "operation": op,
        "backing_paths": [{"workload": card["workload"], "role": card["evidence_path"]["role"]}],
        "risk_types": [scenario],
        "risk_sinks": [str(op.get("resource") or "unknown") + "/" + str(op.get("subresource") or "none")],
    }


def semantic_capability_key(cap: dict[str, Any]) -> tuple[str, ...]:
    """Identity-free permission meaning used for multi-positive alignment.

    The five collection augmentations intentionally vary the subject/path or
    executor while preserving the effective risky operation.  Names, UIDs and
    authorization-path identity are omitted from both encoders, so treating
    such variants as negatives would create contradictory supervision.
    """
    op = cap.get("operation") or {}
    scope = op.get("scope") or {}
    return (
        str(op.get("api_group") or ""), str(op.get("verb") or ""),
        str(op.get("resource") or ""), str(op.get("subresource") or ""),
        str(scope.get("type") or ""),
        *sorted(str(value) for value in cap.get("risk_types") or []),
        *sorted(str(value) for value in cap.get("risk_sinks") or []),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--feature-version", choices=("v2", "v4"), default="v2")
    args = parser.parse_args()
    if args.output_dir.exists(): raise SystemExit(f"refusing to overwrite: {args.output_dir}")
    executions = [row for row in rows(args.dataset_dir / "executions.jsonl") if row.get("status") in {"completed", "completed_control"}]
    caps: dict[str, dict[str, Any]] = {}; episodes = []; own_pairs = []; counts: Counter[str] = Counter(); skipped: list[dict[str, str]] = []
    for execution in executions:
        work = next(args.dataset_dir.glob(f"rep_*/{execution['execution_id']}"), None)
        if work is None: raise SystemExit("missing execution directory: " + execution["execution_id"])
        card = json.loads((work / "risk_card.json").read_text(encoding="utf-8"))
        support = [event(raw, line, args.feature_version) for line, raw in enumerate(rows(work / "sysdig_events.json"), 1)
                   if not str(raw.get("proc.name") or "").startswith("runc:")]
        if not support:
            skipped.append({"execution_id": execution["execution_id"], "reason": "no_non_runtime_bootstrap_sysdig_events"})
            continue
        cap = capability(card, execution["scenario"], execution["split"], execution["augmentation"])
        caps.setdefault(cap["capability_id"], cap)
        episode_id = execution["execution_id"]
        episodes.append({"episode_id": episode_id, "split": execution["split"], "sysdig_support": support,
                         "scenario": execution["scenario"], "augmentation": execution["augmentation"],
                         "augmentation_group": execution["augmentation_group"], "control": not bool(execution["association_label"])})
        own_pairs.append({"capability_id": cap["capability_id"], "episode_id": episode_id, "label": int(execution["association_label"])})
        if execution["association_label"]:
            counts[execution["split"]] += 1
    args.output_dir.mkdir(parents=True)
    write_jsonl(args.output_dir / "capabilities.jsonl", list(caps.values()))
    write_jsonl(args.output_dir / "episodes.jsonl", episodes)
    episode_by_id = {row["episode_id"]: row for row in episodes}
    semantic_keys = {capability_id: semantic_capability_key(cap) for capability_id, cap in caps.items()}
    all_pairs = []
    for cap in caps.values():
        for own in own_pairs:
            episode = episode_by_id[own["episode_id"]]
            if cap["split"] != episode["split"]: continue
            same_semantics = semantic_keys[cap["capability_id"]] == semantic_keys[own["capability_id"]]
            positive = same_semantics and own["label"] == 1
            if positive:
                negative_type = ""
            elif same_semantics:
                negative_type = "granted_but_not_used"
            elif cap["operation"].get("resource") == caps[own["capability_id"]]["operation"].get("resource"):
                negative_type = "hard_same_resource_wrong_capability"
            else:
                negative_type = "random_cross_capability"
            all_pairs.append({"capability_id": cap["capability_id"], "episode_id": episode["episode_id"], "label": int(positive), "negative_type": negative_type})
    write_jsonl(args.output_dir / "pairs.jsonl", all_pairs)
    split_counts = {split: {"capabilities": sum(row["split"] == split for row in caps.values()), "episodes": sum(row["split"] == split for row in episodes)} for split in ("train", "val", "test")}
    report = {
        "source": str(args.dataset_dir.resolve()), "positive_episodes": dict(counts), "pairs": len(all_pairs),
        "labels": dict(Counter("positive" if row["label"] else row["negative_type"] for row in all_pairs)),
        "splits": split_counts,
        "augmentation_episodes": dict(Counter(row["augmentation"] for row in episodes)), "skipped": skipped,
        "audit_usage": "offline controlled-pair verification only; omitted from encoder inputs",
        "pair_label_policy": "all identity-free equivalent augmentations of an effective permission are multi-positive; only semantically distinct capabilities are negatives",
        "feature_version": args.feature_version,
        "identifiers_omitted_from_encoder": ["names", "uids", "audit ids", "behavior labels"],
    }
    (args.output_dir / "dataset_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "manifest.json").write_text(json.dumps({
        "source": str(args.dataset_dir.resolve()), "positive_episodes": dict(counts), "pairs": len(all_pairs),
        "audit_usage": "offline controlled-pair verification only; omitted from encoder inputs",
        "pair_label_policy": "all identity-free equivalent augmentations of an effective permission are multi-positive; only semantically distinct capabilities are negatives",
        "feature_version": args.feature_version,
        "identifiers_omitted_from_encoder": ["names", "uids", "audit ids", "behavior labels"],
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
