#!/usr/bin/env python3
"""Versioned Kubernetes RBAC reachability analysis."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def objects(snapshot: dict[str, Any], name: str) -> Iterable[dict[str, Any]]:
    value = snapshot.get("resources", {}).get(name, {}) or {}
    if value.get("items") is not None: return value.get("items") or []
    return [value] if value.get("kind") else []


def split_resource(value: str) -> tuple[str, str]:
    values = value.split("/", 1)
    return values[0], values[1] if len(values) == 2 else ""


def high_risk(verb: str, resource: str, subresource: str) -> bool:
    # Keep broad resource grants visible; do not invent concrete resources.
    return (resource == "*" or
            (resource == "secrets" and verb in {"get", "list", "watch", "*"}) or
            (resource == "serviceaccounts" and subresource == "token") or
            (resource == "pods" and subresource == "exec") or
            (resource in {"deployments", "daemonsets", "statefulsets"} and verb in {"create", "update", "patch", "*"}) or
            (resource in {"roles", "clusterroles", "rolebindings", "clusterrolebindings"} and verb in {"create", "update", "patch", "bind", "escalate", "*"}) or
            verb == "impersonate" or (resource == "nodes" and (subresource == "proxy" or verb in {"patch", "update", "*"})) or
            (resource in {"certificatesigningrequests", "persistentvolumes", "validatingwebhookconfigurations", "namespaces"} and verb in {"create", "patch", "update", "*"}))


def service_account(workload: dict[str, Any]) -> str:
    spec = workload.get("spec", {})
    if workload.get("kind") != "Pod": spec = spec.get("template", {}).get("spec", {})
    return str(spec.get("serviceAccountName") or "default")


def card_key(card: dict[str, Any]) -> str:
    return json.dumps({name: card[name] for name in ("subject", "operation", "workload", "evidence_path")}, sort_keys=True)


def analyse(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    namespace = str(snapshot.get("namespace") or "")
    roles: dict[tuple[str, str, str], dict[str, Any]] = {}
    for kind, source in (("Role", "roles"), ("ClusterRole", "clusterroles")):
        for role in objects(snapshot, source):
            meta = role.get("metadata", {})
            roles[(kind, "" if kind == "ClusterRole" else str(meta.get("namespace") or namespace), str(meta.get("name") or ""))] = role
    workloads = list(objects(snapshot, "pods")) + list(objects(snapshot, "deployments"))
    cards = []
    for source in ("rolebindings", "clusterrolebindings"):
        for binding in objects(snapshot, source):
            meta, ref = binding.get("metadata", {}), binding.get("roleRef", {})
            role_kind = str(ref.get("kind") or "Role"); scope = "cluster" if binding.get("kind") == "ClusterRoleBinding" else "namespace"
            # A namespaced RoleBinding may grant a ClusterRole.  Role lookup is
            # determined by roleRef.kind, while effective permission scope is
            # determined by the Binding kind.
            role_ns = "" if role_kind == "ClusterRole" else str(meta.get("namespace") or namespace)
            role = roles.get((role_kind, role_ns, str(ref.get("name") or "")))
            if not role: continue
            for subject in binding.get("subjects", []) or []:
                if subject.get("kind") != "ServiceAccount": continue
                subject_ns = str(subject.get("namespace") or meta.get("namespace") or namespace)
                attached = [item for item in workloads if str(item.get("metadata", {}).get("namespace") or namespace) == subject_ns and service_account(item) == str(subject.get("name") or "")]
                for rule in role.get("rules", []) or []:
                    for raw in rule.get("resources", []) or []:
                        resource, subresource = split_resource(str(raw))
                        for verb in rule.get("verbs", []) or []:
                            if not high_risk(str(verb), resource, subresource): continue
                            for workload in attached or [{"kind": "unattached", "metadata": {}}]:
                                work_meta = workload.get("metadata", {})
                                card = {"schema_version": "permission-risk-card-v2", "subject": {"kind": "ServiceAccount", "namespace": subject_ns, "name": subject.get("name")}, "operation": {"api_group": ",".join(rule.get("apiGroups", []) or []), "verb": verb, "resource": resource, "subresource": subresource, "scope": scope, "resource_names": rule.get("resourceNames", []) or []}, "workload": {"kind": workload.get("kind"), "namespace": work_meta.get("namespace", subject_ns), "name": work_meta.get("name", ""), "uid": work_meta.get("uid", "")}, "evidence_path": {"binding": {"kind": binding.get("kind"), "namespace": meta.get("namespace", ""), "name": meta.get("name", "")}, "role": {"kind": role_kind, "namespace": role_ns, "name": ref.get("name", "")}}, "graph": {"nodes": ["workload", "subject", "role", "resource"], "edges": ["uses", "bound_to", "allows"]}}
                                # apiGroups are alternatives, not a compound API
                                # domain such as "apps,extensions". Keep one
                                # effective permission per group.
                                for group in dict.fromkeys(rule.get("apiGroups") or [""]):
                                    expanded = {**card, "operation": {**card["operation"], "api_group": str(group)}}
                                    expanded["risk_id"] = card_key(expanded)
                                    cards.append(expanded)
    return cards


def temporal(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    previous = {card_key(card) for card in analyse(before)}
    cards = analyse(after)
    for card in cards: card["temporal_state"] = "unchanged" if card_key(card) in previous else "newly_granted"
    return cards


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("before", type=Path); parser.add_argument("output", type=Path); parser.add_argument("--after", type=Path); args = parser.parse_args()
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8")) if args.after else before
    cards = temporal(before, after)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(card, sort_keys=True) + "\n" for card in cards), encoding="utf-8")


if __name__ == "__main__": main()
