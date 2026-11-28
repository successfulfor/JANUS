"""Small cluster-runtime helpers used only by the controlled collector."""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

AUDIT_CONTAINER = "k8s-attack-lab-control-plane"
AUDIT_PATH = "/var/log/kubernetes/audit.log"
SYSDIG_HELPER_IMAGE = "sysdig/sysdig:0.41.3"
NODE_NAMES = ("k8s-attack-lab-control-plane", "k8s-attack-lab-worker", "k8s-attack-lab-worker2")
SYSDIG_EVENT_TYPES = ("clone", "clone3", "fork", "vfork", "execve", "execveat", "procexit", "openat", "connect", "setns")


def run(command: Sequence[str], *, check: bool = True, timeout: int | None = 120) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(list(command), text=True, capture_output=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError("command failed: " + " ".join(command) + "\n" + result.stderr[-2000:])
    return result


def response_success(event: dict[str, Any]) -> bool:
    status = event.get("responseStatus") or {}
    try: code = int(status.get("code") or 0)
    except (TypeError, ValueError): code = 0
    return 100 <= code < 300 if code else str(status.get("status") or "").lower() != "failure"


def audit_cursor() -> dict[str, int]:
    result = run(["docker", "exec", AUDIT_CONTAINER, "stat", "-c", "%i %s", AUDIT_PATH])
    inode, size = result.stdout.split()
    return {"inode": int(inode), "size": int(size), "started_ns": __import__("time").time_ns()}


def capture_audit_delta(cursor: dict[str, int], output: Path) -> list[dict[str, Any]]:
    current = audit_cursor()
    if current["inode"] == cursor["inode"] and current["size"] >= cursor["size"]:
        command = f"tail -c +{cursor['size'] + 1} {shlex.quote(AUDIT_PATH)}"
    else:
        command = f"cat {shlex.quote(AUDIT_PATH)}*"
    raw = run(["docker", "exec", AUDIT_CONTAINER, "sh", "-c", command]).stdout.splitlines()
    events, seen = [], set()
    for line in raw:
        try: event = json.loads(line)
        except json.JSONDecodeError: continue
        key = (str(event.get("auditID") or ""), str(event.get("stage") or ""), str(event.get("stageTimestamp") or ""))
        if key not in seen:
            seen.add(key); events.append(event)
    output.write_text("".join(json.dumps(event, sort_keys=True) + "\n" for event in events), encoding="utf-8")
    return events


def stop_process(process: subprocess.Popen[str] | None, timeout: int = 15) -> None:
    if process is None or process.poll() is not None: return
    name = str(getattr(process, "_capture_name", ""))
    if name:
        run(["docker", "kill", "--signal=SIGINT", name], check=False, timeout=20)
    else:
        try: os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError: return
    try: process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if name: run(["docker", "rm", "-f", name], check=False, timeout=20)
        else: os.killpg(process.pid, signal.SIGTERM)
