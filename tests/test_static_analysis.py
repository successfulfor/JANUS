#!/usr/bin/env python3
"""Regression: a namespaced RoleBinding can reference a ClusterRole."""
import sys
import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import static_analysis


def main() -> None:
    snapshot = {"namespace": "ns", "resources": {
        "roles": {"items": []},
        "clusterroles": {"items": [{"kind": "ClusterRole", "metadata": {"name": "exec"}, "rules": [{"apiGroups": [""], "resources": ["pods/exec"], "verbs": ["create"]}]}]},
        "rolebindings": {"items": [{"kind": "RoleBinding", "metadata": {"namespace": "ns", "name": "grant"}, "roleRef": {"kind": "ClusterRole", "name": "exec"}, "subjects": [{"kind": "ServiceAccount", "namespace": "ns", "name": "actor"}]}]},
        "clusterrolebindings": {"items": []},
        "pods": {"items": [{"kind": "Pod", "metadata": {"namespace": "ns", "name": "actor"}, "spec": {"serviceAccountName": "actor"}}]},
        "deployments": {"items": []},
    }}
    cards = static_analysis.analyse(snapshot)
    assert any(card["operation"]["resource"] == "pods" and card["operation"]["subresource"] == "exec" for card in cards), cards
    assert len(cards) == 1 and cards[0]['operation']['api_group'] == ''
    assert cards[0]['operation']['scope'] == 'namespace'
    multi = copy.deepcopy(snapshot)
    multi['resources']['clusterroles']['items'][0]['rules'] = [
        {'apiGroups': ['apps', 'extensions'], 'resources': ['deployments'], 'verbs': ['patch']}]
    original = copy.deepcopy(multi)
    expanded = static_analysis.analyse(multi)
    assert len(expanded) == 2
    assert {x['operation']['api_group'] for x in expanded} == {'apps', 'extensions'}
    assert len({x['risk_id'] for x in expanded}) == 2
    assert multi == original
    assert all(x['temporal_state'] == 'unchanged' for x in static_analysis.temporal(multi, multi))


if __name__ == "__main__":
    main()
