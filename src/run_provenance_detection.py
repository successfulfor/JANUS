#!/usr/bin/env python3
"""Run Runtime-Only and permission-aware causal provenance detection.

This is a direct adapter for this project's per-execution Sysdig collection.
All mapped causal edges are retained. The permission model never filters edges
or provides an attack label. --causal-history restricts gates to observed
prefixes and injects them after scoring the current edge. The default preserves
the historical direct-gate implementation for reproduction only.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_pairs import capability, event, family, rows
from train_association import PermissionGraphEncoder, SysdigSequenceEncoder, graph_batch, sequence_batch


FIELD = re.compile(r"\b([A-Za-z0-9_.-]+)=([^\s]+)")
PARENT = re.compile(r"\bptid=(\d+)")
PROCESS = re.compile(r"\bpid=(\d+)")
GRAPH_MAPPING_VERSION = "sysdig-open-name-process-map-v4-container-scoped-pid"


def write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as out:
        for value in values:
            out.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def fields(info: str) -> dict[str, str]:
    return dict(FIELD.findall(info or ""))


def endpoint(info: dict[str, str]) -> str:
    return info.get("fd.name") or info.get("tuple") or info.get("fd") or "unknown-endpoint"


def resource_semantics(name: str) -> str:
    name = name.lower()
    if "permission-chain-" in name:
        return "ground_truth_marker"
    if "serviceaccount/token" in name:
        return "serviceaccount_token"
    if "kubeconfig" in name:
        return "kubeconfig"
    if "kubectl" in name:
        return "kubernetes_client_binary"
    if "https_executor" in name:
        return "kubernetes_https_executor"
    return "file"


def endpoint_semantics(name: str) -> str:
    name = name.lower()
    return "kubernetes_api_endpoint" if any(value in name for value in ("kubernetes.default", "kube-apiserver")) else "network_endpoint"


def semantic_signature(relation: str, dynamic: dict[str, Any]) -> str:
    """Anonymous Sysdig event semantics used as the causal prediction target."""
    terms = ",".join(sorted(str(value) for value in dynamic.get("semantic_terms") or [])) or "none"
    return "|".join((relation, str(dynamic.get("process_family") or "unknown"), str(dynamic.get("result") or "unknown"), terms))


def object_for(raw: dict[str, Any], run_id: str, line: int, thread_process: dict[str, str] | None = None) -> tuple[dict[str, str], dict[str, str], str] | None:
    """Map a Sysdig event to the fixed three-node, four-relation graph schema.

    Raw Sysdig records are retained in the collection.  Events which cannot
    express one of the four declared causal relations are intentionally not
    turned into synthetic graph nodes.
    """
    raw_info = str(raw.get("evt.info") or "")
    info = fields(raw_info)
    tid = str(raw.get("thread.tid") or "unknown")
    container = str(raw.get("container.id") or "")
    thread_key = f"{container}:{tid}" if container else tid
    actor_prefix = f"{run_id}:container:{container}:actor:pid:" if container else f"{run_id}:actor:pid:"
    # Sysdig's thread.tid changes for every worker thread.  The pid carried in
    # evt.info is the physical process identity; bounded executions make it
    # sufficient to avoid PID reuse within a run.
    pid_match = PROCESS.search(raw_info)
    # OPEN/CONNECT often omit pid. Do not replace a known process identity
    # with its worker TID on the next event from that thread.
    pid = str(raw.get("proc.pid") or (pid_match.group(1) if pid_match else
              (thread_process or {}).get(thread_key, tid)))
    if thread_process is not None:
        thread_process[thread_key] = pid
    proc = family(str(raw.get("proc.name") or "unknown"))
    source = {"id": f"{actor_prefix}{pid}", "type": "actor", "label": proc}
    relation = str(raw.get("evt.type") or "unknown").lower()
    if relation in {"clone", "clone3", "fork", "vfork"}:
        # A CLONE_THREAD child shares the caller's process.  It is not a
        # process-provenance relation, even when its parent TID has not yet
        # appeared in the bounded Sysdig stream.
        if "CLONE_THREAD" in raw_info:
            return None
        parent = PARENT.search(raw_info)
        if not parent:
            return None
        parent_tid = f"{container}:{parent.group(1)}" if container else parent.group(1)
        parent_id = thread_process.get(parent_tid, parent.group(1)) if thread_process is not None else parent.group(1)
        if parent_id == pid:
            return None  # a thread clone is already represented by its process node
        source = {"id": f"{actor_prefix}{parent_id}", "type": "actor", "label": "parent"}
        return source, {"id": f"{actor_prefix}{pid}", "type": "actor", "label": proc}, "CLONE"
    if relation in {"open", "openat", "openat2", "execve", "execveat"}:
        name = (raw.get("fd.name") or info.get("filename") or info.get("fd.name")
                or info.get("exe") or info.get("name"))
        label = resource_semantics(name or "")
        if not name or label == "ground_truth_marker":
            return None
        return source, {"id": f"{run_id}:resource:{name}", "type": "resource", "label": label}, "EXECUTE" if relation.startswith("exec") else "OPEN"
    if relation in {"connect", "sendto", "recvfrom"}:
        name = endpoint(info)
        if name == "unknown-endpoint":
            return None
        return source, {"id": f"{run_id}:net_target:{name}", "type": "net_target", "label": endpoint_semantics(name)}, "CONNECT"
    return None


def execution_dir(root: Path, execution_id: str) -> Path:
    found = list(root.glob(f"rep_*/{execution_id}"))
    if len(found) != 1:
        raise ValueError(f"expected one execution directory for {execution_id}, found {len(found)}")
    return found[0]


def build_runs(raw_dir: Path, feature_version: str = "v2") -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for execution in rows(raw_dir / "executions.jsonl"):
        if execution.get("status") != "completed":
            continue
        work = execution_dir(raw_dir, execution["execution_id"])
        card = json.loads((work / "risk_card.json").read_text(encoding="utf-8"))
        cap = capability(card, execution["scenario"], execution["split"], execution["augmentation"])
        cap["capability_id"] = execution["execution_id"]
        edges = []
        raw_events = 0
        unmapped_events = 0
        thread_process: dict[str, str] = {}
        for line, raw in enumerate(rows(work / "sysdig_events.json"), 1):
            raw_events += 1
            mapped = object_for(raw, execution["execution_id"], line, thread_process)
            if mapped is None:
                unmapped_events += 1
                continue
            source, target, relation = mapped
            dynamic = event(raw, line, feature_version)
            edges.append({
                "event_id": f"{execution['execution_id']}:{line}", "line": line,
                "ts_ns": int(raw.get("evt.outputtime") or 0), "relation": relation,
                "source": source, "target": target, "dynamic": dynamic,
                "prediction_type": semantic_signature(relation, dynamic),
            })
        edges.sort(key=lambda edge: (edge["ts_ns"], edge["line"]))
        runs.append({
            "run_id": execution["execution_id"], "split": execution["split"], "source_split": execution["split"],
            "scenario": execution["scenario"], "attack_category": "dynamic_privilege_escalation" if execution["scenario"] in {"role_rule_expansion", "binding_expansion"} else "existing_permission_abuse",
            "label_id": int(execution.get("behavior_label") == "malicious"),
            "capability": cap, "edges": edges, "raw_events": raw_events, "unmapped_events": unmapped_events,
        })
    return runs


def one_class_holdout(runs: list[dict[str, Any]]) -> dict[str, int]:
    """Keep benign source splits and reserve every malicious run for testing."""
    for run in runs:
        if run["label_id"]:
            run["split"] = "test"
    return dict(Counter(f"{run['split']}:{'malicious' if run['label_id'] else 'benign'}" for run in runs))


def annotate(runs: list[dict[str, Any]], model_dir: Path, device: torch.device, causal_prefix: bool = False) -> None:
    """Attach q_i,k and a_i,j to every edge, without thresholding the graph.

    Association training excludes the runtime bootstrap process (``runc``).
    Keep those edges in the provenance graph, but exclude them from only this
    encoder input so train and inference have the same event distribution.
    """
    state = torch.load(model_dir / "model.pt", map_location=device, weights_only=False)
    if state.get('static_encoder_version') == 'minilm_shared_projection_v1':
        raise ValueError('semantic-static A requires the v4 BCE native_node_detection inference, not this legacy mixed-score entry')
    graph = PermissionGraphEncoder(len(state["static_vocab"]), state["dim"]).to(device)
    sequence = SysdigSequenceEncoder(len(state["event_vocab"]), state["dim"]).to(device)
    graph.load_state_dict(state["graph_encoder"]); sequence.load_state_dict(state["sysdig_encoder"])
    graph.eval(); sequence.eval()
    scale = torch.tensor(float(state["evidence_scale"]), device=device)
    bias = torch.tensor(float(state["evidence_bias"]), device=device)
    with torch.no_grad():
        for run_index, run in enumerate(runs, 1):
            gx, go = graph_batch([run["capability"]], state["static_vocab"], device)
            permission_vector = graph(gx, go)[0].cpu().tolist()
            run["permission_vector"] = permission_vector
            for edge in run["edges"]:
                edge["association"] = {"evidence_probability": 0.0, "support_weight": 0.0}
            relevant = [edge for edge in run["edges"] if edge["dynamic"].get("process_family") != "runc"]
            for start in range(0, len(relevant), 32):
                part = relevant[start:start + 32]
                # Prefix scoring prevents later events in a bidirectional
                # association encoder from changing an earlier edge's gate.
                ends = range(1, len(part) + 1) if causal_prefix else [len(part)]
                episodes = [{"episode_id": run["run_id"], "sysdig_support": [edge["dynamic"] for edge in part[:end]]} for end in ends]
                sx, so, sl = sequence_batch(episodes, state["event_vocab"], device)
                chunk_vector, _, _, support = sequence(sx, so, sl, return_events=True)
                score = (graph(gx, go) * chunk_vector).sum(dim=1)
                probabilities = torch.sigmoid(score * scale + bias).cpu().tolist()
                for index, edge in enumerate(part):
                    row = index if causal_prefix else 0
                    edge["association"] = {"evidence_probability": probabilities[row], "support_weight": float(support[row, index].cpu())}
            if run_index == 1 or run_index % 100 == 0 or run_index == len(runs):
                print(json.dumps({"phase": "association_annotation", "completed_runs": run_index, "total_runs": len(runs), "causal_prefix": causal_prefix}), flush=True)


def token_vocab(runs: list[dict[str, Any]]) -> dict[str, int]:
    values = {"<unk>"}
    for run in runs:
        for edge in run["edges"]:
            values.add("src:" + edge["source"]["type"]); values.add("dst:" + edge["target"]["type"])
            values.add("src_label:" + edge["source"]["label"]); values.add("dst_label:" + edge["target"]["label"])
    return {token: index for index, token in enumerate(sorted(values))}


class CausalProvenancePredictor(nn.Module):
    """ORTHRUS-style causal graph-state relation predictor.

    Node states receive only preceding interactions.  `use_permission` adds the
    paper's gated permission residual to a historical edge message.
    """
    def __init__(self, tokens: dict[str, int], relations: dict[str, int], permission_dim: int, hidden: int, use_permission: bool) -> None:
        super().__init__()
        self.tokens, self.relations, self.hidden, self.use_permission = tokens, relations, hidden, use_permission
        self.token = nn.Embedding(len(tokens), hidden)
        self.relation = nn.Embedding(len(relations), hidden)
        self.permission = nn.Linear(permission_dim, hidden, bias=False) if use_permission else None
        self.history = nn.GRUCell(hidden * 2, hidden)
        self.node = nn.GRUCell(hidden * 2, hidden)
        self.decoder = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Linear(hidden, len(relations)))

    def node_feature(self, node: dict[str, str], side: str, device: torch.device) -> torch.Tensor:
        keys = (f"{side}:{node['type']}", f"{side}_label:{node['label']}")
        ids = [self.tokens.get(key, self.tokens["<unk>"]) for key in keys]
        return self.token(torch.tensor(ids, device=device)).mean(dim=0)

    def run_scores(self, run: dict[str, Any]) -> tuple[torch.Tensor, list[float]]:
        device = next(self.parameters()).device
        states: dict[str, torch.Tensor] = {}
        history = torch.zeros(self.hidden, device=device)
        losses: list[torch.Tensor] = []; values: list[float] = []
        permission = torch.tensor(run["permission_vector"], dtype=torch.float32, device=device)
        for edge in run["edges"]:
            src0 = self.node_feature(edge["source"], "src", device); dst0 = self.node_feature(edge["target"], "dst", device)
            src = states.get(edge["source"]["id"], src0); dst = states.get(edge["target"]["id"], dst0)
            residual = torch.zeros_like(history)
            if self.use_permission:
                association = edge["association"]
                residual = association["evidence_probability"] * association["support_weight"] * self.permission(permission)
            target = torch.tensor([self.relations.get(edge["prediction_type"], self.relations["<unseen>"])], device=device)
            loss = F.cross_entropy(self.decoder(torch.cat((src, dst, history + residual)).unsqueeze(0)), target)
            losses.append(loss); values.append(float(loss.detach().cpu()))
            message = self.relation(target)[0] + (src0 + dst0) / 2
            message = message + residual
            history = self.history(torch.cat((message, (src + dst) / 2)), history)
            update = torch.cat((message, history))
            states[edge["source"]["id"]] = self.node(update, src)
            states[edge["target"]["id"]] = self.node(update, dst)
        return torch.stack(losses).mean(), values


class TemporalGraphAttentionPredictor(nn.Module):
    """A compact ORTHRUS-style temporal graph encoder with bounded neighbor history.

    Before scoring an edge, each endpoint attends to its preceding graph
    neighbors.  The current edge is then scored by both its coarse causal
    relation and its anonymous runtime semantic signature.
    """
    def __init__(self, tokens: dict[str, int], semantics: dict[str, int], permission_dim: int, hidden: int, use_permission: bool, neighbor_size: int = 8, causal_history: bool = False) -> None:
        super().__init__()
        self.causal_history = causal_history
        self.tokens, self.semantics, self.hidden, self.use_permission, self.neighbor_size = tokens, semantics, hidden, use_permission, neighbor_size
        self.token = nn.Embedding(len(tokens), hidden)
        self.relation = nn.Embedding(4, hidden)
        self.semantic = nn.Embedding(len(semantics), hidden)
        self.recency = nn.Embedding(neighbor_size, hidden)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.context_norm = nn.LayerNorm(hidden)
        self.history = nn.GRUCell(hidden * 2, hidden)
        self.node = nn.GRUCell(hidden * 2, hidden)
        self.permission = nn.Linear(permission_dim, hidden, bias=False) if use_permission else None
        self.relation_decoder = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Linear(hidden, 4))
        self.semantic_decoder = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Linear(hidden, len(semantics)))

    def node_feature(self, node: dict[str, str], side: str, device: torch.device) -> torch.Tensor:
        keys = (f"{side}:{node['type']}", f"{side}_label:{node['label']}")
        return self.token(torch.tensor([self.tokens.get(key, self.tokens["<unk>"]) for key in keys], device=device)).mean(dim=0)

    def context(self, state: torch.Tensor, history: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        recent = history[-self.neighbor_size:]
        if not recent:
            return state
        neighbor, relation = zip(*recent)
        values = torch.stack([node + edge for node, edge in zip(neighbor, relation)])
        positions = torch.arange(len(recent), device=state.device)
        values = values + self.recency(positions)
        query = self.query(state)
        weights = torch.softmax(self.key(values) @ query / math.sqrt(self.hidden), dim=0)
        aggregate = (weights[:, None] * self.value(values)).sum(dim=0)
        return self.context_norm(state + aggregate)

    def run_scores(self, run: dict[str, Any]) -> tuple[torch.Tensor, list[float]]:
        device = next(self.parameters()).device
        states: dict[str, torch.Tensor] = {}
        neighbors: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)
        global_history = torch.zeros(self.hidden, device=device)
        permission = torch.tensor(run["permission_vector"], dtype=torch.float32, device=device)
        losses: list[torch.Tensor] = []; values: list[float] = []
        relation_ids = {"CLONE": 0, "EXECUTE": 1, "OPEN": 2, "CONNECT": 3}
        for edge in run["edges"]:
            left, right = edge["source"], edge["target"]
            left_state = states.get(left["id"], self.node_feature(left, "src", device))
            right_state = states.get(right["id"], self.node_feature(right, "dst", device))
            left_context = self.context(left_state, neighbors[left["id"]])
            right_context = self.context(right_state, neighbors[right["id"]])
            residual = torch.zeros_like(global_history)
            if self.use_permission:
                association = edge["association"]
                residual = association["evidence_probability"] * association["support_weight"] * self.permission(permission)
            decoder_history = global_history if self.causal_history else global_history + residual
            decoder_input = torch.cat((left_context, right_context, decoder_history)).unsqueeze(0)
            relation_id = relation_ids[edge["relation"]]
            relation_loss = F.cross_entropy(self.relation_decoder(decoder_input), torch.tensor([relation_id], device=device))
            semantic_id = self.semantics.get(edge["prediction_type"], self.semantics["<unseen>"])
            semantic_loss = F.cross_entropy(self.semantic_decoder(decoder_input), torch.tensor([semantic_id], device=device))
            loss = relation_loss + 0.5 * semantic_loss
            losses.append(loss); values.append(float(loss.detach().cpu()))
            message = self.relation(torch.tensor(relation_id, device=device)) + self.semantic(torch.tensor(semantic_id, device=device))
            message = message + residual
            global_history = self.history(torch.cat((message, (left_context + right_context) / 2)), global_history)
            next_left = self.node(torch.cat((message, right_context)), left_context)
            next_right = self.node(torch.cat((message, left_context)), right_context)
            states[left["id"]], states[right["id"]] = next_left, next_right
            neighbors[left["id"]].append((next_right, message)); neighbors[right["id"]].append((next_left, message))
        return torch.stack(losses).mean(), values


def quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q, method="higher"))


def ap(labels: list[int], scores: list[float]) -> float:
    total = sum(labels)
    if not total: return 0.0
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    hit = 0; rank = 0; value = 0.0
    for _, indices in groupby(order, key=lambda index: scores[index]):
        group = list(indices); positive = sum(labels[index] for index in group)
        hit += positive; rank += len(group)
        value += positive * hit / rank
    return value / total


def binary_metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, float | int]:
    predicted = [int(score > threshold) for score in scores]
    tp = sum(label and pred for label, pred in zip(labels, predicted)); fp = sum(not label and pred for label, pred in zip(labels, predicted))
    positives = sum(labels); negatives = len(labels) - positives
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / positives if positives else 0.0
    fn = positives - tp; tn = negatives - fp
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"nodes": len(labels), "malicious_nodes": positives, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "threshold": threshold, "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "fpr": fp / negatives if negatives else 0.0, "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0, "auprc": ap(labels, scores)}


def node_scores(run: dict[str, Any], losses: list[float]) -> dict[str, dict[str, Any]]:
    """ORTHRUS-style max aggregation: each edge loss contributes to both endpoints."""
    result: dict[str, dict[str, Any]] = {}
    for edge, loss in zip(run["edges"], losses):
        for node in (edge["source"], edge["target"]):
            previous = result.get(node["id"])
            if previous is None or loss > previous["score"]:
                result[node["id"]] = {"execution_id": run["run_id"], "node_id": node["id"], "node_type": node["type"], "node_label": node["label"], "score": loss, "support_event_id": edge["event_id"]}
    return result


def read_node_truth(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows(path):
        node_id = str(row.get("node_id") or "")
        label = row.get("label")
        if not node_id or label not in {0, 1} or node_id in result:
            raise ValueError(f"invalid or duplicate node ground truth: {path}")
        result[node_id] = row
    if not result:
        raise ValueError(f"empty node ground truth: {path}")
    return result


def type_thresholds(nodes: list[dict[str, Any]]) -> dict[str, float]:
    """Same 1% calibration target for each declared node type, no labels used."""
    groups: dict[str, list[float]] = defaultdict(list)
    for node in nodes:
        groups[node["node_type"]].append(float(node["score"]))
    return {kind: max(quantile(scores, .99), 1e-12) for kind, scores in groups.items()}


def initialize_permission_adapter(model: TemporalGraphAttentionPredictor, state: dict[str, Any]) -> None:
    """Start at the exact frozen runtime model and learn only W_p."""
    if model.permission is None or not model.causal_history:
        raise ValueError("permission adaptation requires causal permission history")
    if state.get("permission_injection") or state.get("backbone") != "temporal_graph_attention" or not state.get("causal_history"):
        raise ValueError("adapter source must be a causal runtime-only checkpoint")
    if model.tokens != state["tokens"] or model.semantics != state["relations"]:
        raise ValueError("adapter and runtime checkpoint must use the same training vocabularies")
    result = model.load_state_dict(state["state_dict"], strict=False)
    if result.missing_keys != ["permission.weight"] or result.unexpected_keys:
        raise ValueError(f"incompatible runtime checkpoint: {result}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    nn.init.zeros_(model.permission.weight)
    model.permission.weight.requires_grad_(True)


def train_and_evaluate(runs: list[dict[str, Any]], truth: dict[str, dict[str, Any]], output: Path, use_permission: bool, epochs: int, hidden: int, seed: int, device: torch.device, backbone: str, causal_history: bool = False, select_by_validation: bool = False, threshold_by_node_type: bool = False, runtime_checkpoint: Path | None = None) -> dict[str, Any]:
    name = "permission_aware" if use_permission else "runtime_only"
    train = [run for run in runs if run["split"] == "train" and not run["label_id"]]
    val = [run for run in runs if run["split"] == "val" and not run["label_id"]]
    test = [run for run in runs if run["split"] == "test"]
    if not train or not val or not test or any(run["label_id"] for run in train + val):
        raise ValueError("detector requires benign train/val and a held-out test split")
    tokens = token_vocab(train)
    relations = {"<unseen>": 0}
    relations.update({relation: index + 1 for index, relation in enumerate(sorted({edge["prediction_type"] for run in train for edge in run["edges"]}))})
    torch.manual_seed(seed)
    if backbone == "temporal_graph_attention":
        model = TemporalGraphAttentionPredictor(tokens, relations, len(runs[0]["permission_vector"]), hidden, use_permission, causal_history=causal_history).to(device)
    else:
        model = CausalProvenancePredictor(tokens, relations, len(runs[0]["permission_vector"]), hidden, use_permission).to(device)
    if runtime_checkpoint is not None:
        if not use_permission or backbone != "temporal_graph_attention" or not select_by_validation:
            raise ValueError("permission adaptation requires a temporal model and benign validation selection")
        initialize_permission_adapter(model, torch.load(runtime_checkpoint, map_location=device, weights_only=False))
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-4)
    history = []; best_loss = float("inf"); best_epoch = epochs; best_state = None
    output.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"phase": name, "status": "training", "epochs": epochs, "trainable_parameters": sum(p.numel() for p in trainable), "runtime_checkpoint": str(runtime_checkpoint) if runtime_checkpoint else None}), flush=True)
    for epoch in range(0 if runtime_checkpoint is not None else 1, epochs + 1):
        model.train(); order = list(train); random.Random(seed + epoch).shuffle(order); losses = []
        if epoch:
            for run in order:
                loss, _ = model.run_scores(run)
                if loss.requires_grad:
                    optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(trainable, 1.0); optimizer.step()
                losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            item = {"phase": name, "epoch": epoch, "loss": float(np.mean(losses)) if losses else None}
            if select_by_validation:
                model.eval()
                with torch.no_grad():
                    validation_loss = float(np.mean([float(model.run_scores(run)[0].cpu()) for run in val]))
                item["benign_validation_loss"] = validation_loss
                if validation_loss < best_loss:
                    best_loss, best_epoch = validation_loss, epoch
                    best_state = copy.deepcopy(model.state_dict())
            history.append(item); print(json.dumps(item), flush=True)
            (output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_nodes = [node for run in val for node in node_scores(run, model.run_scores(run)[1]).values()]
        test_nodes = [node for run in test for node in node_scores(run, model.run_scores(run)[1]).values()]
    missing = [node["node_id"] for node in val_nodes + test_nodes if node["node_id"] not in truth]
    if missing:
        raise ValueError(f"node ground truth is missing {len(missing)} scored nodes; first={missing[0]}")
    threshold = quantile([float(node["score"]) for node in val_nodes], .99)
    per_type = type_thresholds(val_nodes) if threshold_by_node_type else {}
    labels = [int(truth[node["node_id"]]["label"]) for node in test_nodes]
    scores = [float(node["score"]) for node in test_nodes]
    for node in test_nodes:
        node["ground_truth"] = int(truth[node["node_id"]]["label"])
        node["ground_truth_source"] = truth[node["node_id"]]["ground_truth_source"]
        node["global_alert"] = int(node["score"] > threshold)
        # Each type has a different loss scale. Ratio calibration keeps the
        # common decision threshold at 1 without using any test labels.
        local_threshold = per_type[node["node_type"]] if per_type else threshold
        node["decision_threshold"] = local_threshold
        node["decision_score"] = node["score"] / local_threshold if per_type else node["score"]
        node["alert"] = int(node["score"] > local_threshold)
    known_joint = {edge["prediction_type"] for run in train for edge in run["edges"]}
    report = {
        "model": "orthrus_style_temporal_graph_attention" if backbone == "temporal_graph_attention" else "gru_sequence_baseline", "permission_injection": use_permission,
        "causal_history": causal_history, "selected_epoch": best_epoch,
        "checkpoint_selection": "minimum benign validation loss; includes unchanged runtime baseline at epoch 0" if runtime_checkpoint else "minimum benign validation loss at epochs 1,5,10,...,last" if select_by_validation else "last epoch",
        "best_benign_validation_loss": best_loss if select_by_validation else None,
        "runtime_checkpoint": str(runtime_checkpoint) if runtime_checkpoint else None,
        "optimization": "frozen runtime backbone; zero-initialized permission projection only" if runtime_checkpoint else "full model from scratch",
        "trainable_parameters": sum(p.numel() for p in trainable),
        "objective": "relation CE + 0.5 joint semantic CE",
        "training": "benign full provenance runs only", "threshold_policy": "99th percentile of benign validation scores per node type; score divided by type threshold" if per_type else "99th percentile of independent benign validation node scores; max edge loss is aggregated to both endpoints",
        "metric_definition": "AP groups tied scores; MCC and confusion matrix use validation-calibrated decisions",
        "ground_truth_sources": dict(Counter(node["ground_truth_source"] for node in test_nodes)),
        "evaluation_scope": "development: coarse controller phase labels" if any("controller_phase_markers" in node["ground_truth_source"] for node in test_nodes) else "node ground truth",
        "events": {"train": sum(len(run["edges"]) for run in train), "val": sum(len(run["edges"]) for run in val), "test": sum(len(run["edges"]) for run in test)},
        "raw_events_not_mapped_to_core_graph": {"train": sum(run["unmapped_events"] for run in train), "val": sum(run["unmapped_events"] for run in val), "test": sum(run["unmapped_events"] for run in test)},
        "unseen_semantic_events": {split: sum(edge["prediction_type"] not in known_joint for run in subset for edge in run["edges"]) for split, subset in {"val": val, "test": test}.items()},
        "history": history, "metrics": {"node_test": binary_metrics(labels, [node["decision_score"] for node in test_nodes], 1.0 if per_type else threshold), "node_test_global_threshold": binary_metrics(labels, scores, threshold), "node_threshold": 1.0 if per_type else threshold, "global_node_threshold": threshold, "node_type_thresholds": per_type, "validation_nodes_by_type": dict(Counter(node["node_type"] for node in val_nodes)), "scored_validation_nodes": len(val_nodes), "scored_test_nodes": len(test_nodes)},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_jsonl(output / "node_predictions.jsonl", test_nodes)
    write_jsonl(output / "validation_node_scores.jsonl", val_nodes)
    torch.save({"state_dict": model.state_dict(), "tokens": tokens, "relations": relations, "permission_injection": use_permission, "backbone": backbone, "causal_history": causal_history, "selected_epoch": best_epoch, "hidden": hidden, "permission_dim": len(runs[0]["permission_vector"]), "runtime_checkpoint": str(runtime_checkpoint) if runtime_checkpoint else None}, output / "model.pt")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_dir", type=Path); parser.add_argument("association_model", type=Path); parser.add_argument("output_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=30); parser.add_argument("--hidden", type=int, default=64); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--device", default="auto")
    parser.add_argument("--models", default="runtime_only,permission_aware", help="comma-separated subset: runtime_only,permission_aware")
    parser.add_argument("--node-ground-truth", type=Path, help="node_ground_truth.jsonl created by build_node_ground_truth.py")
    parser.add_argument("--backbone", choices=("temporal_graph_attention", "gru_sequence_baseline"), default="temporal_graph_attention")
    parser.add_argument("--one-class-holdout", action="store_true", help="reserve all malicious runs for test while retaining benign source splits")
    parser.add_argument("--causal-history", action="store_true", help="score with past permission messages only; association uses observed prefixes")
    parser.add_argument("--select-by-validation", action="store_true", help="select checkpoint by benign validation loss, not final test labels")
    parser.add_argument("--threshold-by-node-type", action="store_true", help="calibrate the same 99th percentile separately for actor/resource/net_target")
    args = parser.parse_args()
    if args.output_dir.exists(): raise SystemExit(f"refusing to overwrite: {args.output_dir}")
    if args.causal_history and args.backbone != "temporal_graph_attention":
        raise SystemExit("causal-history requires temporal_graph_attention")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cpu": torch.set_num_threads(1)
    model_state = torch.load(args.association_model / "model.pt", map_location="cpu", weights_only=False)
    feature_version = str(model_state.get("feature_version", "v2"))
    runs = build_runs(args.raw_dir, feature_version)
    if not runs: raise SystemExit("no completed executions")
    split_policy = "source_split"
    split_counts = dict(Counter(f"{run['split']}:{'malicious' if run['label_id'] else 'benign'}" for run in runs))
    if args.one_class_holdout:
        split_policy = "benign_source_split__all_malicious_test"
        split_counts = one_class_holdout(runs)
    truth_path = args.node_ground_truth or args.raw_dir / "node_ground_truth.jsonl"
    if not truth_path.is_file():
        raise SystemExit("node-level detection requires node ground truth; run build_node_ground_truth.py after a marker-enabled collection")
    truth = read_node_truth(truth_path)
    graph_nodes = {node["id"] for run in runs for edge in run["edges"] for node in (edge["source"], edge["target"])}
    missing = graph_nodes - truth.keys()
    if missing:
        raise SystemExit(f"node ground truth does not cover the current graph: {len(missing)} missing nodes; regenerate GT with the same mapper")
    annotate(runs, args.association_model, device, causal_prefix=args.causal_history)
    args.output_dir.mkdir(parents=True)
    write_jsonl(args.output_dir / "provenance_runs.jsonl", runs)
    manifest = {"raw_input": str(args.raw_dir.resolve()), "association_model": str(args.association_model.resolve()), "association_feature_version": feature_version, "backbone": args.backbone, "runs": len(runs), "detector_split_policy": split_policy, "detector_split_counts": split_counts, "core_graph_events": sum(len(run["edges"]) for run in runs), "raw_events": sum(run["raw_events"] for run in runs), "node_ground_truth": str(truth_path.resolve()), "policy": "three node types (actor/resource/net_target), four relations (CLONE/EXECUTE/OPEN/CONNECT); raw non-core Sysdig events are retained but never become synthetic nodes"}
    manifest.update({"causal_history": args.causal_history, "association_context": "observed prefix; injected after current score" if args.causal_history else "full chunk; direct current gate (legacy)", "epochs": args.epochs, "seed": args.seed, "select_by_validation": args.select_by_validation, "threshold_by_node_type": args.threshold_by_node_type})
    manifest.update({"graph_mapping_version": GRAPH_MAPPING_VERSION,
                     "graph_nodes": len(graph_nodes),
                     "graph_relations": dict(Counter(edge["relation"] for run in runs for edge in run["edges"])),
                     "ground_truth_sources": dict(Counter(truth[node_id]["ground_truth_source"] for node_id in graph_nodes))})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    requested = {value for value in args.models.split(",") if value}
    if not requested or requested - {"runtime_only", "permission_aware"}:
        raise SystemExit("--models must contain runtime_only and/or permission_aware")
    result = {}
    if "runtime_only" in requested:
        result["runtime_only"] = train_and_evaluate(runs, truth, args.output_dir / "runtime_only", False, args.epochs, args.hidden, args.seed, device, args.backbone, args.causal_history, args.select_by_validation, args.threshold_by_node_type)
    if "permission_aware" in requested:
        result["permission_aware"] = train_and_evaluate(runs, truth, args.output_dir / "permission_aware", True, args.epochs, args.hidden, args.seed, device, args.backbone, args.causal_history, args.select_by_validation, args.threshold_by_node_type)
    (args.output_dir / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
