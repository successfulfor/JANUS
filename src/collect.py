#!/usr/bin/env python3
"""Collect leakage-controlled static--Audit--Sysdig permission-use episodes.

It grants and exercises one capability per scenario script, never the complete
13-capability set. Labels are written only to truth metadata, not Kubernetes
object names, labels, or model feature files.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCENARIOS = [
    ("01_secret_access", "secret_access", "get", "", "secrets", "", "namespace"),
    ("02_serviceaccount_token", "serviceaccount_token", "create", "", "serviceaccounts", "token", "namespace"),
    ("03_csr_certificate", "csr_certificate", "create", "certificates.k8s.io", "certificatesigningrequests", "", "cluster"),
    ("04_pod_exec", "pod_exec", "create", "", "pods", "exec", "namespace"),
    ("05_workload_mutation", "workload_mutation", "create", "apps", "deployments", "", "namespace"),
    ("06_persistent_volume", "persistent_volume", "create", "", "persistentvolumes", "", "cluster"),
    ("07_role_rule_expansion", "role_rule_expansion", "patch", "rbac.authorization.k8s.io", "roles", "", "namespace"),
    ("08_binding_expansion", "binding_expansion", "create", "rbac.authorization.k8s.io", "rolebindings", "", "namespace"),
    ("09_impersonation", "impersonation", "impersonate", "", "serviceaccounts", "", "cluster"),
    ("10_kubelet_proxy", "kubelet_proxy", "get", "", "nodes", "proxy", "cluster"),
    ("11_node_modification", "node_modification", "patch", "", "nodes", "", "cluster"),
    ("12_admission_webhook", "admission_webhook", "create", "admissionregistration.k8s.io", "validatingwebhookconfigurations", "", "cluster"),
    ("13_namespace_modification", "namespace_modification", "patch", "", "namespaces", "", "cluster"),
]
BY_NAME = {row[1]: row for row in SCENARIOS}
SHORT_NAMES = {
    "secret_access": "secret", "serviceaccount_token": "token", "csr_certificate": "csr",
    "pod_exec": "exec", "workload_mutation": "work", "persistent_volume": "pv",
    "role_rule_expansion": "role", "binding_expansion": "bind", "impersonation": "imp",
    "kubelet_proxy": "proxy", "node_modification": "node", "admission_webhook": "webhook",
    "namespace_modification": "namespace",
}
SCRIPTS = ROOT / "scenarios"
sys.path.insert(0, str(HERE))
import runtime
import static_analysis


class CollectorError(RuntimeError):
    pass


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def run(command: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, text=True, capture_output=True, env=env)
    if check and result.returncode:
        raise CollectorError("command failed: " + " ".join(command) + "\n" + result.stderr[-4000:])
    return result


def kube(context: str, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run(["kubectl", "--context", context, *args], check=check)


def kube_json(context: str, args: list[str]) -> dict[str, Any]:
    result = kube(context, [*args, "-o", "json"])
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise CollectorError("kubectl did not return a JSON object")
    return value


def split_for(repetition: int) -> str:
    if repetition <= 10:
        return "train"
    if repetition <= 13:
        return "val"
    return "test"


def retry_jobs(manifest: dict[str, Any], previous: list[dict[str, Any]], failures: list[dict[str, str]]) -> list[tuple[int, tuple[str, ...], str, bool, str]]:
    """Assign legacy failure records to the still-missing augmentation slots."""
    if manifest.get("detection_layout"):
        raise CollectorError("retry recovery currently supports association collections only")
    augmentations = [str(value) for value in manifest.get("augmentations") or []]
    repetitions = int(manifest.get("repetitions") or 0)
    scenarios = [str(value) for value in manifest.get("scenarios") or []]
    expected = {
        (repetition, scenario, mode, dormant, augmentation)
        for repetition in range(1, repetitions + 1)
        for scenario in scenarios
        for mode, dormant in (("benign", False), ("malicious", False), ("benign", True))
        for augmentation in augmentations
    }
    completed = {
        (int(row["repetition"]), str(row["scenario"]), str(row["behavior_label"]), int(row["association_label"]) == 0, str(row["augmentation"]))
        for row in previous
        if row.get("status") in {"completed", "completed_control"}
    }
    missing = expected - completed
    if len(missing) != len(failures):
        raise CollectorError(f"retry list does not exactly match missing jobs: missing={len(missing)} failures={len(failures)}")
    result: list[tuple[int, tuple[str, ...], str, bool, str]] = []
    for record in failures:
        repetition = int(record["repetition"]); scenario = str(record["scenario"])
        mode = str(record["mode"]); dormant = str(record["dormant"]) == "True"
        candidates = [augmentation for augmentation in augmentations if (repetition, scenario, mode, dormant, augmentation) in missing]
        if not candidates:
            raise CollectorError(f"retry record has no missing augmentation slot: {record}")
        augmentation = min(candidates, key=lambda value: (sum(key[-1] == value for key in missing), value))
        missing.remove((repetition, scenario, mode, dormant, augmentation))
        result.append((repetition, BY_NAME[scenario], mode, dormant, augmentation))
    if missing:
        raise CollectorError(f"retry plan left {len(missing)} missing jobs")
    return result


def script_path(mode: str, script_id: str) -> Path:
    path = SCRIPTS / mode / f"{script_id}.sh"
    if not path.is_file():
        raise CollectorError(f"missing scenario script: {path}")
    return path


def clean_id(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())[:10]


def runtime_markers(run_token: str) -> dict[str, str]:
    prefix = f"/tmp/permission-chain-{run_token}"
    return {stage: f"{prefix}-{stage}" for stage in (
        "benign-business-start", "attack-foothold", "attack-credential-access",
        "capability-use", "capability-use-complete", "local-impact-observed",
    )}


def script_env(args: argparse.Namespace, scenario_id: str, marker: Path, variant: str, augmentation: str) -> dict[str, str]:
    env = dict(**__import__("os").environ)
    env.update({
        "KUBE_CONTEXT": args.context,
        "SCENARIO_ID": scenario_id,
        "SCENARIO_NODE": args.actor_node,
        "SCENARIO_MARKER_FILE": str(marker),
        "SCENARIO_VARIANT": variant,
        "SCENARIO_SUBJECT_VARIANT": "alternate" if augmentation == "subject" else "base",
        "SCENARIO_PATH_VARIANT": "alternate" if augmentation == "path" else "base",
        "SCENARIO_CONTEXT_VARIANT": "alternate" if augmentation == "context" else "base",
        "SCENARIO_EXECUTOR": "https" if augmentation == "https" else "kubectl",
    })
    return env


def invoke(path: Path, step: str, env: dict[str, str], output: Path) -> None:
    result = run([str(path), step], env=env, check=False)
    output.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise CollectorError(f"{path.name} {step} failed; see {output}")


def list_or_empty(context: str, args: list[str]) -> dict[str, Any]:
    result = kube(context, [*args, "-o", "json"], check=False)
    if result.returncode:
        return {"apiVersion": "v1", "items": []}
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"apiVersion": "v1", "items": []}
    return value if isinstance(value, dict) else {"apiVersion": "v1", "items": []}


def static_snapshot(context: str, namespace: str, prefix: str, output: Path) -> None:
    resources = {
        "roles": list_or_empty(context, ["-n", namespace, "get", "roles"]),
        "rolebindings": list_or_empty(context, ["-n", namespace, "get", "rolebindings"]),
        "serviceaccounts": list_or_empty(context, ["-n", namespace, "get", "serviceaccounts"]),
        "pods": list_or_empty(context, ["-n", namespace, "get", "pods"]),
        "deployments": list_or_empty(context, ["-n", namespace, "get", "deployments"]),
        "secrets": list_or_empty(context, ["-n", namespace, "get", "secrets"]),
        "clusterroles": list_or_empty(context, ["get", "clusterroles"]),
        "clusterrolebindings": list_or_empty(context, ["get", "clusterrolebindings"]),
        "persistentvolumes": list_or_empty(context, ["get", "persistentvolume", f"{prefix}-pv"]),
        "webhooks": list_or_empty(context, ["get", "validatingwebhookconfiguration", f"{prefix}-webhook"]),
    }
    write_json(output, {"schema_version": "permission-chain-static-v1", "namespace": namespace, "resources": resources})


def actor_inventory(context: str, namespace: str, pod_name: str = "actor") -> dict[str, str]:
    pod = kube_json(context, ["-n", namespace, "get", "pod", pod_name])
    meta = pod.get("metadata") or {}
    spec = pod.get("spec") or {}
    statuses = (pod.get("status") or {}).get("containerStatuses") or []
    status = next((item for item in statuses if item.get("name") == "actor"), {})
    return {
        "kind": "ServiceAccount",
        "name": pod_name,
        "namespace": namespace,
        "username": f"system:serviceaccount:{namespace}:{pod_name}",
        "pod_name": pod_name,
        "pod_uid": str(meta.get("uid") or ""),
        "container_id": str(status.get("containerID") or "").split("://")[-1],
        "node_name": str(spec.get("nodeName") or ""),
    }


def analysed_risk_card(snapshot_path: Path, scenario: tuple[str, ...], actor: dict[str, str], prefix: str) -> dict[str, Any]:
    _, name, verb, group, resource, subresource, scope = scenario
    cards = static_analysis.analyse(json.loads(snapshot_path.read_text(encoding="utf-8")))
    card = next((value for value in cards if value["subject"]["name"] == actor["name"] and value["operation"].get("verb") == verb and value["operation"].get("api_group") == group and value["operation"].get("resource") == resource and value["operation"].get("subresource") == subresource and value["operation"].get("scope") == scope), None)
    if card is None: raise CollectorError(f"static analysis did not recover target capability: {name}")
    card["risk_id"] = f"{prefix}:{name}"
    return card


def write_risk_delta(before: Path, after: Path, output: Path) -> None:
    cards = static_analysis.temporal(json.loads(before.read_text(encoding="utf-8")), json.loads(after.read_text(encoding="utf-8")))
    output.write_text("".join(json.dumps(card, sort_keys=True) + "\n" for card in cards), encoding="utf-8")


def audit_group(event: dict[str, Any]) -> str:
    obj = event.get("objectRef") or {}
    group = str(obj.get("apiGroup") or "")
    if not group:
        version = str(obj.get("apiVersion") or "")
        if "/" in version:
            group = version.split("/", 1)[0]
    return group


def expected_dynamic(scenario: str, namespace: str, prefix: str, variant: str) -> dict[str, str]:
    if scenario == "impersonation":
        return {
            "verb": "get", "api_group": "", "resource": "secrets",
            "subresource": "", "namespace": namespace,
            "name": "secret-b",
            "audit_semantics": "impersonated_api_request",
            "impersonated_username": f"system:serviceaccount:{namespace}:subject-b",
        }
    _, _, verb, group, resource, subresource, scope = BY_NAME[scenario]
    names = {
        "secret_access": f"secret-{variant}",
        "serviceaccount_token": f"subject-{variant}",
        "csr_certificate": f"{prefix}-request-{variant}",
        "pod_exec": "exec-target",
        "workload_mutation": f"worker-{variant}",
        "persistent_volume": f"{prefix}-pv",
        "role_rule_expansion": "managed-role",
        "binding_expansion": f"binding-{variant}",
        "kubelet_proxy": "",
        "node_modification": "",
        "admission_webhook": f"{prefix}-webhook",
        "namespace_modification": namespace,
    }
    return {
        "verb": verb, "api_group": group, "resource": resource, "subresource": subresource,
        "namespace": namespace if scope == "namespace" else "", "name": names.get(scenario, ""),
        "audit_semantics": "direct_api_operation",
    }


def anchors(events: list[dict[str, Any]], expected: dict[str, str], actor: dict[str, str]) -> list[str]:
    result: list[str] = []
    for event in events:
        if str(event.get("stage") or "") != "ResponseComplete" or not runtime.response_success(event):
            continue
        obj = event.get("objectRef") or {}
        if (str(event.get("verb") or "") != expected["verb"] or audit_group(event) != expected["api_group"] or
                str(obj.get("resource") or "") != expected["resource"] or str(obj.get("subresource") or "") != expected["subresource"]):
            continue
        if expected["namespace"] and str(obj.get("namespace") or "") != expected["namespace"]:
            continue
        if expected["name"] and str(obj.get("name") or "") != expected["name"]:
            continue
        user = event.get("user") or {}
        imp = event.get("impersonatedUser") or {}
        if expected["audit_semantics"] == "impersonated_api_request":
            if str(imp.get("username") or "") != expected["impersonated_username"]:
                continue
        elif str(user.get("username") or "") != actor["username"]:
            continue
        audit_id = str(event.get("auditID") or "")
        if audit_id:
            result.append(audit_id)
    return sorted(set(result))


def wait_for_audit_anchor(cursor: dict[str, int], output: Path, expected: dict[str, str], actor: dict[str, str], seconds: float) -> tuple[list[dict[str, Any]], list[str]]:
    """Wait for the asynchronous Audit backend; never infer an absent anchor."""
    deadline = time.monotonic() + seconds
    events: list[dict[str, Any]] = []
    while True:
        events = runtime.capture_audit_delta(cursor, output)
        matched = anchors(events, expected, actor)
        if matched or time.monotonic() >= deadline:
            return events, matched
        time.sleep(0.5)


def node_ids() -> dict[str, str]:
    values: dict[str, str] = {}
    for node in runtime.NODE_NAMES:
        result = run(["docker", "inspect", "--format={{.Id}}", node], check=False)
        if result.returncode:
            raise CollectorError(f"cannot inspect Kind node {node}")
        values[node] = result.stdout.strip().lower()
    return values


def actor_runtime(actor: dict[str, str]) -> None:
    """Resolve the inner containerd task before collecting its Sysdig events."""
    container_id = actor.get("container_id", "").lower()
    node = actor.get("node_name", "")
    if len(container_id) < 12 or not node:
        raise CollectorError("Actor lacks a containerd ID or Kind node")
    tasks = run(["docker", "exec", node, "ctr", "-n", "k8s.io", "tasks", "ls"])
    task_pid = next(
        (line.split()[1] for line in tasks.stdout.splitlines()
         if line.startswith(container_id) and len(line.split()) >= 2),
        "",
    )
    if not task_pid.isdigit():
        raise CollectorError(f"cannot resolve containerd task for {container_id[:12]}")
    cgroups = run(["docker", "exec", node, "cat", f"/proc/{task_pid}/cgroup"])
    cgroup = next((line.split("::", 1)[1] for line in cgroups.stdout.splitlines() if line.startswith("0::")), "")
    if container_id not in cgroup:
        raise CollectorError(f"Actor cgroup does not contain {container_id[:12]}")
    actor["task_pid"] = task_pid
    actor["cgroup"] = cgroup


def start_capture(args: argparse.Namespace, work: Path, actor: dict[str, str]) -> tuple[Any, Any, Any, Any]:
    capture_args = SimpleNamespace(
        context=args.context,
        cluster_name=args.cluster_name,
        runtime_interval=args.runtime_interval,
        no_sysdig=args.no_sysdig,
        keep_scap=args.keep_scap,
        kind_node_container_ids=args.kind_node_container_ids,
        sysdig_version="permission-chain",
    )
    cursor = runtime.audit_cursor()
    # The chrooted Docker helper does not share the caller's working directory.
    scap = (work / "sysdig_events.scap.part").resolve()
    log = (work / "sysdig_driver.log").open("w", encoding="utf-8")
    if args.no_sysdig:
        (work / "sysdig_events.json").touch()
        return capture_args, cursor, None, log, scap
    actor_runtime(actor)
    capture_name = f"pc-sysdig-{work.name}-{uuid.uuid4().hex[:8]}"
    event_types = ",".join(runtime.SYSDIG_EVENT_TYPES)
    sysdig_filter = (
        f"thread.cgroups contains {actor['container_id']} and evt.dir=< "
        f"and evt.type in ({event_types})"
    )
    sysdig = subprocess.Popen(
        [
            "docker", "run", "--rm", "--privileged", "--name", capture_name,
            "-v", "/:/host", "-v", "/dev:/host/dev",
            "-e", f"SYSDIG_FILTER={sysdig_filter}",
            "-e", f"SYSDIG_SCAP={scap}",
            "--entrypoint", "/bin/sh", runtime.SYSDIG_HELPER_IMAGE, "-c",
            "unset HOST_ROOT; exec chroot /host /usr/bin/sysdig -q -s 8192 -w \"$SYSDIG_SCAP\" \"$SYSDIG_FILTER\"",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    setattr(sysdig, "_capture_name", capture_name)
    time.sleep(max(3.0, args.runtime_interval * 3))
    if sysdig.poll() is not None:
        log.flush()
        raise CollectorError(f"Actor Sysdig exited during startup; see {work / 'sysdig_driver.log'}")
    return capture_args, cursor, sysdig, log, scap


def convert_actor_sysdig(scap: Path, output: Path, log_path: Path, actor: dict[str, str]) -> int:
    """Keep only events whose kernel-resolved container ID is the Actor ID."""
    prefix = actor["container_id"].lower()[:12]
    records = 0
    with output.open("w", encoding="utf-8") as out, log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            ["/usr/bin/sysdig", "-r", str(scap), "-pc", "-s", "8192", "-j"],
            stdout=subprocess.PIPE, stderr=log, text=True,
        )
        assert process.stdout is not None
        for raw in process.stdout:
            if not raw.strip():
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError as exc:
                process.kill()
                process.wait()
                raise CollectorError(f"invalid Actor Sysdig JSON: {exc}") from exc
            if not str(event.get("container.id") or "").lower().startswith(prefix):
                continue
            event["container.name"] = actor["pod_name"]
            event["k8s.pod.uid"] = actor["pod_uid"]
            event["mapping_role"] = "actor_cgroup"
            out.write(json.dumps(event, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n")
            records += 1
        if process.wait() != 0:
            raise CollectorError(f"Actor Sysdig conversion failed; see {log_path}")
    if not records:
        raise CollectorError("Actor Sysdig capture contains no Actor events")
    return records


def stop_capture(capture_args: Any, process: Any, log: Any, scap: Path, work: Path, actor: dict[str, str]) -> int:
    runtime.stop_process(process)
    if log is not None and not log.closed:
        log.close()
    if capture_args.no_sysdig:
        return 0
    if not scap.is_file() or scap.stat().st_size == 0:
        raise CollectorError("Sysdig capture is empty")
    converted = work / "sysdig_events.json"
    records = convert_actor_sysdig(scap, converted, work / "sysdig_driver.log", actor)
    if capture_args.keep_scap:
        scap.rename(work / "sysdig_events.scap")
    else:
        scap.unlink()
    return records


def build_pairs(executions: list[dict[str, Any]], output: Path, seed: int) -> None:
    positives = [row for row in executions if row["association_label"] == 1 and row["resolved_audit_ids"]]
    dormant = [row for row in executions if row["association_label"] == 0]
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    for row in positives:
        pairs.append({"static_execution_id": row["execution_id"], "audit_execution_id": row["execution_id"], "association_label": 1, "negative_type": ""})
        same = [other for other in positives if other["split"] == row["split"] and other["scenario"] == row["scenario"] and other["execution_id"] != row["execution_id"]]
        different = [other for other in positives if other["split"] == row["split"] and other["scenario"] != row["scenario"]]
        for group, kind in ((same, "same_capability_wrong_instance"), (different, "different_capability")):
            if group:
                other = rng.choice(group)
                pairs.append({"static_execution_id": row["execution_id"], "audit_execution_id": other["execution_id"], "association_label": 0, "negative_type": kind})
        unused = [other for other in dormant if other["split"] == row["split"] and other["scenario"] == row["scenario"]]
        if unused:
            other = rng.choice(unused)
            pairs.append({"static_execution_id": other["execution_id"], "audit_execution_id": row["execution_id"], "association_label": 0, "negative_type": "granted_but_not_used"})
    write_jsonl(output, pairs)


def collect_one(args: argparse.Namespace, root: Path, scenario: tuple[str, ...], mode: str, repetition: int, ordinal: int, dormant: bool, augmentation: str) -> dict[str, Any]:
    script_id, name, *_ = scenario
    execution_id = f"pc-{repetition:02d}-{ordinal:03d}-{uuid.uuid4().hex[:8]}"
    run_token = clean_id(execution_id)
    variant = random.Random(f"{args.seed}:{execution_id}").choice(("a", "b", "c"))
    work = root / f"rep_{repetition:02d}" / execution_id
    work.mkdir(parents=True)
    marker = work / "markers.log"
    env = script_env(args, run_token, marker, variant, augmentation)
    node_markers = runtime_markers(run_token)
    script = script_path(mode, script_id)
    prefix = f"pc-{SHORT_NAMES[name]}-{run_token}"
    namespace = prefix
    setup_log = work / "setup.log"
    try:
        invoke(script, "--setup", env, setup_log)
        static_before = work / "static_before.json"
        static_snapshot(args.context, namespace, prefix, static_before)
        actor = actor_inventory(args.context, namespace, "actor-alt" if augmentation == "subject" else "actor")
        card = analysed_risk_card(static_before, scenario, actor, prefix)
        write_json(work / "risk_card.json", card)
        if dormant:
            capture_args, cursor, sysdig, sysdig_log, scap = start_capture(args, work, actor)
            start_ns = time.time_ns()
            actor_sysdig_events = 0
            try:
                result = kube(args.context, ["-n", namespace, "exec", actor["pod_name"], "-c", "actor", "--", "/bin/sh", "-ceu", "KUBECONFIG=/etc/pc/kubeconfig /usr/local/bin/kubectl -n " + namespace + " get pod exec-target -o name >/dev/null"])
                if result.returncode:
                    raise CollectorError("dormant control operation failed")
                time.sleep(args.dormant_seconds)
            finally:
                end_ns = time.time_ns()
                actor_sysdig_events = stop_capture(capture_args, sysdig, sysdig_log, scap, work, actor)
            control = {"verb": "get", "api_group": "", "resource": "pods", "subresource": "", "namespace": namespace, "name": "exec-target", "audit_semantics": "direct_api_operation"}
            events, control_ids = wait_for_audit_anchor(cursor, work / "audit_events.jsonl", control, actor, args.audit_settle_seconds)
            if not control_ids:
                raise CollectorError(f"{execution_id}: dormant control Audit anchor was not found")
            static_after = work / "static_after.json"; static_snapshot(args.context, namespace, prefix, static_after); write_risk_delta(static_before, static_after, work / "risk_delta.jsonl")
            row = {
                "execution_id": execution_id, "repetition": repetition, "split": split_for(repetition),
                "scenario": name, "behavior_label": mode, "association_label": 0,
                "augmentation": augmentation, "augmentation_group": f"{repetition}:{name}",
                "scenario_variant": variant,
                "association_reason": "audit_confirmed_other_operation_without_target_use", "start_ts_ns": start_ns, "end_ts_ns": end_ns,
                "actor": actor, "actor_sysdig_events": actor_sysdig_events, "risk_card_path": "risk_card.json", "resolved_audit_ids": [],
                "control_audit_ids": control_ids, "expected_dynamic": control,
                "runtime_markers": node_markers, "status": "completed_control",
            }
            write_json(work / "execution.json", row)
            return row
        capture_args, cursor, sysdig, sysdig_log, scap = start_capture(args, work, actor)
        start_ns = time.time_ns()
        actor_sysdig_events = 0
        try:
            invoke(script, "--execute", env, work / "execute.log")
            # Give the final in-container phase marker time to reach Sysdig.
            time.sleep(max(0.5, args.runtime_interval * 2))
        finally:
            end_ns = time.time_ns()
            actor_sysdig_events = stop_capture(capture_args, sysdig, sysdig_log, scap, work, actor)
        expected = expected_dynamic(name, namespace, prefix, variant)
        events, matched = wait_for_audit_anchor(cursor, work / "audit_events.jsonl", expected, actor, args.audit_settle_seconds)
        static_after = work / "static_after.json"; static_snapshot(args.context, namespace, prefix, static_after); write_risk_delta(static_before, static_after, work / "risk_delta.jsonl")
        row = {
            "execution_id": execution_id, "repetition": repetition, "split": split_for(repetition),
            "scenario": name, "behavior_label": mode, "association_label": 1,
            "augmentation": augmentation, "augmentation_group": f"{repetition}:{name}",
            "scenario_variant": variant,
            "association_reason": "same_static_card_and_observed_api_use",
            "start_ts_ns": start_ns, "end_ts_ns": end_ns, "actor": actor,
            "actor_sysdig_events": actor_sysdig_events,
            "risk_card_path": "risk_card.json", "resolved_audit_ids": matched,
            "expected_dynamic": expected, "runtime_markers": node_markers,
            "status": "completed" if matched else "unresolved_audit_anchor",
        }
        write_json(work / "execution.json", row)
        if not matched:
            raise CollectorError(f"{execution_id}: expected Audit anchor was not found")
        if not args.no_sysdig and not actor_sysdig_events:
            raise CollectorError(f"{execution_id}: expected Actor Sysdig events were not found")
        return row
    finally:
        invoke(script, "--cleanup", env, work / "cleanup.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=18)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--context", default="kind-k8s-attack-lab")
    parser.add_argument("--cluster-name", default="k8s-attack-lab")
    parser.add_argument("--actor-node", default="k8s-attack-lab-worker")
    parser.add_argument("--runtime-interval", type=float, default=0.5)
    parser.add_argument("--dormant-seconds", type=float, default=2.0)
    parser.add_argument("--audit-settle-seconds", type=float, default=10.0)
    parser.add_argument("--execution-retries", type=int, default=2)
    parser.add_argument("--no-sysdig", action="store_true")
    parser.add_argument("--keep-scap", action="store_true", help="retain the duplicate binary Sysdig capture for replay")
    parser.add_argument("--no-dormant", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scenarios", help="comma-separated scenario names; defaults to all 13")
    parser.add_argument("--augmentations", default="base,subject,path,https,context", help="base,subject,path,https,context")
    parser.add_argument("--detection-layout", action="store_true", help="independent detector corpus: benign train/val and benign+malicious test")
    parser.add_argument("--retry-failures", type=Path, help="append retries from a prior failures.json; existing successful executions are preserved")
    parser.add_argument("--resume-partial", action="store_true", help="resume an interrupted association collection from complete per-execution records")
    parser.add_argument("--keep-going", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repetitions < 3:
        raise CollectorError("--repetitions must be at least 3")
    if args.execution_retries < 0:
        raise CollectorError("--execution-retries must be non-negative")
    if args.smoke and args.scenarios:
        raise CollectorError("--smoke and --scenarios cannot be combined")
    if args.retry_failures and (args.smoke or args.scenarios or args.detection_layout or args.resume_partial):
        raise CollectorError("--retry-failures cannot be combined with --smoke, --scenarios, or --detection-layout")
    if args.smoke:
        args.repetitions = 3
        scenarios = [row for row in SCENARIOS if row[1] in {"secret_access", "pod_exec"}]
    elif args.scenarios:
        requested = [item.strip() for item in args.scenarios.split(",") if item.strip()]
        unknown = sorted(set(requested) - set(BY_NAME))
        if unknown:
            raise CollectorError("unknown scenarios: " + ", ".join(unknown))
        scenarios = [BY_NAME[item] for item in requested]
    else:
        scenarios = list(SCENARIOS)
    for command in ("kubectl", "docker"):
        if shutil.which(command) is None:
            raise CollectorError(f"required command unavailable: {command}")
    if not args.no_sysdig and not Path("/usr/bin/sysdig").is_file():
        raise CollectorError("/usr/bin/sysdig is required unless --no-sysdig is used")
    augmentations = [item.strip() for item in args.augmentations.split(",") if item.strip()]
    if not augmentations or len(set(augmentations)) != len(augmentations) or set(augmentations) - {"base", "subject", "path", "https", "context"}:
        raise CollectorError("augmentations must be drawn from base,subject,path,https,context")
    if args.detection_layout and (not args.no_dormant or augmentations != ["base"]):
        raise CollectorError("--detection-layout requires --augmentations base --no-dormant")
    args.kind_node_container_ids = node_ids() if not args.no_sysdig else {}
    root = args.output_dir.resolve()
    retry_records: list[dict[str, str]] = []
    previous_executions: list[dict[str, Any]] = []
    if args.resume_partial:
        if not root.is_dir() or not (root / "collection_manifest.json").is_file():
            raise CollectorError("--resume-partial requires an existing collection root and manifest")
        manifest = json.loads((root / "collection_manifest.json").read_text(encoding="utf-8"))
        if (int(manifest.get("repetitions") or 0) != args.repetitions or
                list(manifest.get("scenarios") or []) != [row[1] for row in scenarios] or
                list(manifest.get("augmentations") or []) != augmentations or
                bool(manifest.get("detection_layout"))):
            raise CollectorError("--resume-partial arguments do not match the existing association manifest")
        for execution_path in sorted(root.glob("rep_*/*/execution.json")):
            try:
                record = json.loads(execution_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            required = (execution_path.parent / "risk_card.json", execution_path.parent / "audit_events.jsonl", execution_path.parent / "sysdig_events.json")
            if record.get("status") in {"completed", "completed_control"} and all(path.is_file() for path in required):
                previous_executions.append(record)
        if not previous_executions:
            raise CollectorError("--resume-partial found no complete executions")
        write_jsonl(root / "executions.jsonl", previous_executions)
    elif args.retry_failures:
        if not root.is_dir() or not (root / "collection_manifest.json").is_file() or not (root / "executions.jsonl").is_file():
            raise CollectorError("--retry-failures requires an existing collection root")
        retry_records = json.loads(args.retry_failures.read_text(encoding="utf-8"))
        if not retry_records:
            raise CollectorError("--retry-failures received an empty failure list")
        unknown = sorted({str(row.get("scenario") or "") for row in retry_records} - set(BY_NAME))
        if unknown:
            raise CollectorError("retry list contains unknown scenarios: " + ", ".join(unknown))
        previous_executions = [json.loads(line) for line in (root / "executions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        retry_plan = retry_jobs(json.loads((root / "collection_manifest.json").read_text(encoding="utf-8")), previous_executions, retry_records)
        write_json(root / "recovery_manifest.json", {"schema_version": "permission-chain-recovery-v1", "source_failures": str(args.retry_failures.resolve()), "requested": len(retry_records), "previous_executions": len(previous_executions), "jobs": [{"repetition": repetition, "scenario": scenario[1], "mode": mode, "dormant": dormant, "augmentation": augmentation} for repetition, scenario, mode, dormant, augmentation in retry_plan]})
    else:
        if root.exists() and any(root.iterdir()):
            raise CollectorError(f"refusing non-empty output directory: {root}")
        root.mkdir(parents=True, exist_ok=False)
        plan = {"schema_version": "permission-chain-plan-v1", "repetitions": args.repetitions, "seed": args.seed, "scenarios": [row[1] for row in scenarios], "augmentations": augmentations, "modes": ["benign", "malicious"], "dormant": not args.no_dormant, "detection_layout": args.detection_layout}
        write_json(root / "collection_manifest.json", plan)
    rng = random.Random(args.seed)
    executions: list[dict[str, Any]] = list(previous_executions)
    failures: list[dict[str, str]] = []
    jobs: list[tuple[int, int, tuple[str, ...], str, bool, str]] = []
    if retry_records:
        jobs.extend((repetition, ordinal, scenario, mode, dormant, augmentation) for ordinal, (repetition, scenario, mode, dormant, augmentation) in enumerate(retry_plan, start=1))
    else:
        for repetition in range(1, args.repetitions + 1):
            modes = ("benign", "malicious") if not args.detection_layout or repetition >= 14 else ("benign",)
            round_jobs = [(scenario, mode, False, augmentation) for scenario in scenarios for mode in modes for augmentation in augmentations]
            if not args.no_dormant and not args.detection_layout:
                round_jobs.extend((scenario, "benign", True, augmentation) for scenario in scenarios for augmentation in augmentations)
            rng.shuffle(round_jobs)
            jobs.extend((repetition, ordinal, scenario, mode, dormant, augmentation) for ordinal, (scenario, mode, dormant, augmentation) in enumerate(round_jobs, start=1))
    if args.resume_partial:
        completed = {(int(row["repetition"]), str(row["scenario"]), str(row["behavior_label"]), int(row["association_label"]) == 0, str(row["augmentation"])) for row in previous_executions}
        jobs = [job for job in jobs if (job[0], job[2][1], job[3], job[4], job[5]) not in completed]
    for repetition, ordinal, scenario, mode, dormant, augmentation in jobs:
            last_error: Exception | None = None
            for attempt in range(args.execution_retries + 1):
                try:
                    executions.append(collect_one(args, root, scenario, mode, repetition, ordinal, dormant, augmentation))
                    write_jsonl(root / "executions.jsonl", executions)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
                    time.sleep(min(5.0, 1.0 + attempt))
            if last_error is not None:
                failures.append({"repetition": str(repetition), "scenario": scenario[1], "mode": mode, "dormant": str(dormant), "error": str(last_error)})
                if not args.keep_going:
                    write_json(root / "failures.json", failures)
                    raise last_error
    write_jsonl(root / "executions.jsonl", executions)
    build_pairs(executions, root / "contrastive_pairs.jsonl", args.seed)
    write_json(root / "collection_summary.json", {
        "executions": len(executions), "positive_executions": sum(row["association_label"] == 1 for row in executions),
        "dormant_executions": sum(row["association_label"] == 0 for row in executions),
        "failures": failures, "complete": not failures,
        "recovered_executions": len(executions) - len(previous_executions),
    })
    write_json(root / "failures.json", failures)
    if not failures:
        validator = HERE / "validate.py"
        validation_args = [sys.executable, str(validator), str(root)]
        if not args.no_sysdig:
            validation_args.append("--require-sysdig")
        validation = run(validation_args, check=False)
        if validation.returncode:
            raise CollectorError("final dataset validation failed: " + validation.stderr[-2000:])


if __name__ == "__main__":
    main()
