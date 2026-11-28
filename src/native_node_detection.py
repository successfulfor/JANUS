#!/usr/bin/env python3
"""ORTHRUS-architecture node detector for the locked historical B dataset.

Reuse the vendored GraphTransformer, EdgeTypeDecoder and LastNeighborLoader.
The Sysdig adapter, Word2Vec tokenization and benign-validation threshold below
are project-specific; this is NOT an unmodified official benchmark reproduction.
Raw data, existing GT, A's weights and historical results are never rewritten.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import importlib.util
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict, deque
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import softmax as pyg_softmax

from build_pairs import capability, event, owned_card_indices, recorded_command_terms, rows
from build_legacy_stage_detection_dataset import snapshot
from prepare_legacy_dualview_node_dataset import split_for_round
from run_provenance_detection import object_for, GRAPH_MAPPING_VERSION
from causal_permission_prefix import ACTOR_POLICIES, CausalPermissionPrefix, permission_event_actor
from static_analysis import analyse
from train_association import (PermissionGraphEncoder, SysdigSequenceEncoder,
                               graph_batch, ids,
                               sequence_batch, static_tokens, unit_tokens)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'apt_interleaved_collect_2_12_21/batch_collected_logs_dualview/20260625_dualview_complementarity_v2'
DEFAULT_GT = ROOT / 'data/legacy_dualview_node_v1/node_ground_truth.jsonl'
ASSOCIATION = ROOT / 'results/full_experiment/association_v17_allhard_v5metadata'
RELATIONS = ('CLONE', 'EXECUTE', 'OPEN', 'CONNECT')
SCHEMA = 'historical-orthrus-node-v2-card-event-attention'
SCORE_METADATA = 'inference_score_metadata.json'
OPERATING_POINT = 'operating_point.json'


def score_contract(model_dir, state=None):
    """Recover the frozen A v4 BCE score definition without changing its weights."""
    model_dir = Path(model_dir)
    state = state if state is not None else torch.load(model_dir / 'model.pt', map_location='cpu', weights_only=False)
    metadata_path = model_dir / SCORE_METADATA
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    temperature = state.get('temperature', metadata.get('temperature'))
    if temperature is None:
        raise ValueError(f'missing v4 BCE temperature: add {metadata_path} or use a checkpoint that stores it')
    scale, bias = float(state['evidence_scale']), float(state['evidence_bias'])
    for key, value in (('evidence_scale', scale), ('evidence_bias', bias)):
        if key in metadata and not np.isclose(float(metadata[key]), value):
            raise ValueError(f'{metadata_path} disagrees with frozen checkpoint {key}')
    if float(temperature) <= 0:
        raise ValueError('v4 BCE temperature must be positive')
    operating_path = model_dir / OPERATING_POINT
    operating = json.loads(operating_path.read_text()) if operating_path.is_file() else None
    if operating is not None:
        if operating['model_sha256'] != digest(model_dir / 'model.pt'):
            raise ValueError('A validation operating point belongs to a different checkpoint')
        threshold = float(operating['logit_threshold'])
        if not math.isfinite(threshold):
            raise ValueError('A validation operating point must be finite')
    result = {'version': 'v4_bce_global_prefix_v1', 'temperature': float(temperature),
            'evidence_scale': scale, 'evidence_bias': bias,
            'formula': 's=z@v_prefix/temperature; q=sigmoid(evidence_scale*s+evidence_bias)',
            'temperature_source': ('checkpoint' if 'temperature' in state else metadata.get('temperature_source', 'metadata'))}
    if operating is not None:
        result.update(version='v4_bce_validation_recentered_v1',
                      validation_logit_threshold=threshold,
                      operating_point_sha256=digest(operating_path),
                      formula='BCE_logit=evidence_scale*z@v_prefix/temperature+evidence_bias; q=sigmoid(BCE_logit-validation_logit_threshold) if BCE_logit>=validation_logit_threshold else 0')
    if state.get('score_version')=='fine_local_null_v1':
        result.update(version='fine_local_null_v1',formula='s=sum_u softmax(z@unit)_u*(max_event unit@event-unit@null)/T; BCE_logit=scale*s+bias; same validation rejection')
    return result


def upstream(name):
    path = ROOT / 'baselines/orthrus/src' / (name + '.py')
    spec = importlib.util.spec_from_file_location('orthrus_native_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GraphTransformer = upstream('encoders').GraphTransformer
EdgeTypeDecoder = upstream('decoders').EdgeTypeDecoder
LastNeighborLoader = upstream('temporal').LastNeighborLoader


class PermissionAttentionConv(MessagePassing):
    """ORTHRUS TransformerConv with optional permission attention/message conditioning."""
    def __init__(self, in_channels, out_channels, heads=1, concat=True, dropout=0., edge_dim=None):
        super().__init__(aggr='add', node_dim=0)
        self.out_channels, self.heads, self.concat, self.dropout = out_channels, heads, concat, dropout
        self.lin_key = nn.Linear(in_channels, heads * out_channels)
        self.lin_query = nn.Linear(in_channels, heads * out_channels)
        self.lin_value = nn.Linear(in_channels, heads * out_channels)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False) if edge_dim is not None else None
        self.lin_skip = nn.Linear(in_channels, heads * out_channels if concat else out_channels)

    def forward(self, x, edge_index, edge_attr, attention_bias=None, message_modulation=None):
        heads, channels = self.heads, self.out_channels
        edges = edge_index.size(1)
        if attention_bias is None: attention_bias = edge_attr.new_zeros((edges, heads))
        if message_modulation is None:
            message_modulation = (edge_attr.new_zeros((edges, heads, channels)),
                                  edge_attr.new_zeros((edges, heads, channels)))
        message_scale, message_shift = message_modulation
        query = self.lin_query(x).view(-1, heads, channels)
        key = self.lin_key(x).view(-1, heads, channels)
        value = self.lin_value(x).view(-1, heads, channels)
        out = self.propagate(edge_index, query=query, key=key, value=value,
                             edge_attr=edge_attr, attention_bias=attention_bias,
                             message_scale=message_scale, message_shift=message_shift)
        out = out.view(-1, heads * channels) if self.concat else out.mean(dim=1)
        out = out + self.lin_skip(x)
        return out

    def message(self, query_i, key_j, value_j, edge_attr, attention_bias, message_scale, message_shift, index, ptr, size_i):
        if self.lin_edge is not None:
            edge_attr = self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
            key_j = key_j + edge_attr
        alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(self.out_channels)
        alpha = pyg_softmax(alpha + attention_bias, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        out = value_j + edge_attr if edge_attr is not None else value_j
        out = (1 + torch.tanh(message_scale)) * out + message_shift
        return out * alpha.view(-1, self.heads, 1)


class PermissionAttentionGraphTransformer(nn.Module):
    """Same two-layer ORTHRUS encoder, with zero-compatible edge attention bias."""
    def __init__(self, in_dim, hid_dim, out_dim, edge_dim, dropout, activation, heads):
        super().__init__()
        self.conv = PermissionAttentionConv(in_dim, hid_dim, heads=heads, dropout=dropout, edge_dim=edge_dim)
        self.conv2 = PermissionAttentionConv(hid_dim * heads, out_dim, heads=1, concat=False, dropout=dropout, edge_dim=edge_dim)
        self.dropout, self.activation = nn.Dropout(dropout), activation

    def forward(self, x, edge_index, edge_features, attention_bias=None, message_modulation=None):
        first_bias, second_bias = attention_bias if attention_bias is not None else (None, None)
        first_mod, second_mod = message_modulation if message_modulation is not None else (None, None)
        x = self.activation(self.conv(x, edge_index, edge_features, first_bias, first_mod))
        x = self.dropout(x)
        return self.conv2(x, edge_index, edge_features, second_bias, second_mod)


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def dump(path, value):
    # Atomic progress/checkpoint metadata: a reader never sees half a JSON file.
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def progress(output, **values):
    dump(Path(output) / 'progress.json', values)
    print(json.dumps(values, ensure_ascii=False), flush=True)


def risk_type(card):
    """Derive A's risk vocabulary from RBAC, NEVER from scenario/attack labels."""
    op = card['operation']; resource = op['resource']; sub = op['subresource']
    if op['verb'] == 'impersonate': return 'impersonation'
    if resource == 'nodes': return 'kubelet_proxy' if sub == 'proxy' else 'node_modification'
    if resource == 'pods' and sub == 'exec': return 'pod_exec'
    return {'secrets': 'secret_access', 'serviceaccounts': 'serviceaccount_token',
            'certificatesigningrequests': 'csr_certificate', 'deployments': 'workload_mutation',
            'daemonsets': 'workload_mutation', 'statefulsets': 'workload_mutation',
            'persistentvolumes': 'persistent_volume', 'roles': 'role_rule_expansion',
            'clusterroles': 'role_rule_expansion', 'rolebindings': 'binding_expansion',
            'clusterrolebindings': 'binding_expansion',
            'validatingwebhookconfigurations': 'admission_webhook',
            'namespaces': 'namespace_modification'}.get(resource, 'unknown')


def snapshot_schedule(round_dir):
    """Return every captured state only after its files were complete.

    The manifest start/end times bracket the script, rather than either
    snapshot.  Snapshot file mtimes are preserved from collection and give the
    usable bound: a ``before`` state is available before its stage and an
    ``after`` state becomes available after that stage. These are
    LAST-OBSERVED states, not proof RBAC remained unchanged between captures.
    No Audit/attack label selects K.
    """
    schedule = []
    for transition_index, item in enumerate(rows(round_dir / 'state_transition_manifest.jsonl')):
        for phase_index, phase in enumerate(('before', 'after')):
            paths = [Path(item[f'{phase}_rbac']), Path(item[f'{phase}_pods'])]
            if any(not path.is_file() for path in paths):
                raise ValueError(f'missing recorded {phase} snapshot: {paths}')
            # ``start_ts_ns`` was taken before ``before`` capture and
            # ``end_ts_ns`` after ``after`` capture. Never use either as a
            # proxy for a state that has not yet been observed.
            observed_ns = max(path.stat().st_mtime_ns for path in paths)
            schedule.append((observed_ns, transition_index, phase_index, paths))
    schedule.sort(key=lambda item: item[:3])
    result = []
    previous = -1
    for observed_ns, _, _, paths in schedule:
        # A filesystem can report equal mtimes for sequential captures. The
        # manifest's transition/before-after order is known, so defer a tied
        # state by 1ns rather than granting it at an ambiguous instant.
        observed_ns = max(observed_ns, previous + 1)
        result.append((observed_ns, paths)); previous = observed_ns
    return result


def attributes(raw, node, source):
    """Observed node attributes; no GT, scenario ID or future exec attributes."""
    if node['type'] == 'actor':
        info = str(raw.get('evt.info') or '')
        args = re.search(r'\bargs=(.*?)(?=\s+\w[\w.]*=|$)', info)
        exe = re.search(r'\bexe=([^\s]+)', info)
        # CLONE's parent does not inherit the child's executable/command.
        if source and node.get('label') == 'parent': return ['actor', 'parent']
        return ['actor', str(raw.get('proc.name') or node['label']),
                str(raw.get('proc.exepath') or (exe.group(1) if exe else '')),
                str(raw.get('proc.cmdline') or (args.group(1) if args else ''))]
    separator = ':resource:' if node['type'] == 'resource' else ':net_target:'
    return [node['type'], node['id'].split(separator, 1)[-1]]


def tokens(attrs, command_context=False):
    # Collection filenames encode labels, not behavior. Keep other paths,
    # executable names, command arguments, IPs and ports (unlike the old labels).
    parts = [re.sub(r'(?:benign|malicious)_ground_truth(?:_v\d+)?/\d+_\d+\.sh', '<collection_script>', part.lower())
             for part in attrs]
    # Sysdig command lines encode argument separators as dots.
    if command_context and len(parts) == 4 and parts[0] == 'actor':
        parts[-1] = parts[-1].replace('.', ' ')
    text = ' '.join(parts)
    return re.findall(r'[a-z0-9_<>.-]+', text) or ['<unknown>']


def connect(dataset, readonly=True):
    return sqlite3.connect(f'file:{Path(dataset).resolve() / "graph.sqlite"}?mode={"ro" if readonly else "rw"}', uri=True)


def gt_quality(path):
    manifest = Path(path).parent / 'node_ground_truth_manifest.json'
    if manifest.is_file() and 'script_confirmed_actor_direct_causal_targets' in manifest.read_text(encoding='utf-8'):
        return 'evidence_qualified_provenance'
    if manifest.is_file() and 'script_listed_command_with_sysdig_execute' in manifest.read_text(encoding='utf-8'):
        return 'evidence_qualified_actor'
    return 'stage_window_weak'


def prepare(output, smoke_events=0, node_ground_truth=DEFAULT_GT):
    if output.exists(): raise ValueError(f'refusing to overwrite: {output}')
    for path in (SOURCE, node_ground_truth, ASSOCIATION / 'model.pt'):
        if not path.exists(): raise FileNotFoundError(path)
    output.mkdir(parents=True)
    db = sqlite3.connect(output / 'graph.sqlite')
    db.executescript('''
      CREATE TABLE runs (run TEXT PRIMARY KEY, split TEXT, source TEXT, events INTEGER);
      CREATE TABLE contexts (id INTEGER PRIMARY KEY, run TEXT, observed_ns INTEGER, cards TEXT, provenance TEXT);
      CREATE TABLE edges (id INTEGER PRIMARY KEY, run TEXT, line INTEGER, ts INTEGER,
        src TEXT, dst TEXT, relation INTEGER, src_attrs TEXT, dst_attrs TEXT, dynamic TEXT, context INTEGER);
      CREATE TABLE truth (node TEXT PRIMARY KEY, label INTEGER, source TEXT);
      CREATE TABLE association (edge INTEGER PRIMARY KEY, vector BLOB, probabilities BLOB,
        weights BLOB, support REAL);
    ''')
    counts = Counter(); sources = []; snapshots = []; known_truth = set()
    # Import the existing labels unchanged. Missing labels stay unknown.
    for truth in rows(node_ground_truth):
        node = truth['node_id']
        if node in known_truth: raise ValueError(f'duplicate GT node: {node}')
        known_truth.add(node)
        source = truth['ground_truth_source']
        db.execute('INSERT INTO truth VALUES (?,?,?)', (node, int(truth['label']), json.dumps(source) if isinstance(source, list) else source))
    for idx in range(1, 19):
        round_dir = SOURCE / f'benign_round_{idx}'; run = f'legacy_dualview_round_{idx:02d}'
        split = split_for_round(idx); raw_path = round_dir / 'sysdig_events.json'
        intervals = list(rows(round_dir / 'attack_execution_manifest.jsonl'))
        if split != 'test' and any(x.get('label') == 'malicious' for x in intervals):
            raise ValueError(f'attack interval in benign {split}: {run}')
        stat = raw_path.stat()
        sources.append({'path': str(raw_path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
        times, contexts = [], []
        for timestamp, paths in snapshot_schedule(round_dir):
            cards = analyse(snapshot(*paths))
            # Identical semantic vectors are computed once; all authorization
            # provenance remains in the context record (not just the first card).
            unique = {}
            for card in cards:
                cap = capability(card, risk_type(card), split, 'observed_snapshot')
                key = tuple(static_tokens(cap))
                if key not in unique:
                    unique[key] = {'capability': cap, 'risk_ids': []}
                else:
                    # Semantic dedup must not discard other Pods authorized by
                    # the same operation: their UIDs are attribution metadata.
                    unique[key]['capability']['backing_paths'].extend(cap['backing_paths'])
                unique[key]['risk_ids'].append(card['risk_id'])
            provenance = [{'path': str(p), 'sha256': digest(p)} for p in paths]
            snapshots.extend(provenance)
            cursor = db.execute('INSERT INTO contexts(run,observed_ns,cards,provenance) VALUES (?,?,?,?)',
                                (run, timestamp, json.dumps(list(unique.values())), json.dumps(provenance)))
            times.append(timestamp); contexts.append(cursor.lastrowid)
        threads = {}; n = 0; batch = []
        for line, raw in enumerate(rows(raw_path), 1):
            if smoke_events and line > smoke_events: break
            counts['raw_events'] += 1
            mapped = object_for(raw, run, line, threads)
            if mapped is None:
                counts['unmapped_events'] += 1; continue
            left, right, relation = mapped
            ts = int(raw.get('evt.outputtime') or 0)
            if ts <= 0: raise ValueError(f'invalid timestamp: {raw_path}:{line}')
            pos = bisect.bisect_right(times, ts) - 1
            context = contexts[pos] if pos >= 0 else None
            batch.append((run, line, ts, left['id'], right['id'], RELATIONS.index(relation),
                          json.dumps(attributes(raw, left, True)), json.dumps(attributes(raw, right, False)),
                          json.dumps(event(raw, line, 'v5')), context))
            n += 1; counts[relation] += 1
            counts['events_without_observed_snapshot'] += int(context is None)
            if len(batch) == 4096:
                db.executemany('INSERT INTO edges(run,line,ts,src,dst,relation,src_attrs,dst_attrs,dynamic,context) VALUES (?,?,?,?,?,?,?,?,?,?)', batch)
                db.commit(); batch.clear()
                progress(output, phase='preparing', round=idx, rounds=18, **dict(counts))
        db.executemany('INSERT INTO edges(run,line,ts,src,dst,relation,src_attrs,dst_attrs,dynamic,context) VALUES (?,?,?,?,?,?,?,?,?,?)', batch)
        if n == 0: raise ValueError(f'no graph events in {run}')
        db.execute('INSERT INTO runs VALUES (?,?,?,?)', (run, split, str(raw_path), n)); db.commit()
        progress(output, phase='preparing', round=idx, rounds=18, **dict(counts))
    db.execute('CREATE INDEX edge_time ON edges(run,ts,line)')
    db.execute('CREATE INDEX edge_context ON edges(context)')
    db.commit(); db.close()
    score = score_contract(ASSOCIATION)
    metadata_path = ASSOCIATION / SCORE_METADATA
    contract = {'schema': SCHEMA, 'source_root': str(SOURCE), 'raw_sources': sources,
                'snapshots': snapshots, 'association_model': str(ASSOCIATION),
                'association_sha256': digest(ASSOCIATION / 'model.pt'),
                'association_score_contract': score,
                'association_score_metadata_sha256': digest(metadata_path) if metadata_path.is_file() else None,
                'gt_path': str(node_ground_truth.resolve()), 'gt_sha256': digest(node_ground_truth), 'gt_quality': gt_quality(node_ground_truth),
                'graph_mapping': GRAPH_MAPPING_VERSION, 'smoke_events_per_round': smoke_events,
                'snapshot_semantics': 'last_observed before/after captured snapshot completion mtime; not exact continuous RBAC validity',
                'candidate_semantics': 'all last-observed cards, semantic dedup with provenance; no Audit/GT selection',
                'identity_limit': 'legacy host-PID/TID fallback and path identities; PID lifetime and file-container separation unverified',
                'splits': {'train': list(range(1, 11)), 'val': list(range(11, 14)), 'test': list(range(14, 19))},
                'counts': dict(counts)}
    dump(output / 'dataset_contract.json', contract)
    progress(output, phase='prepared', smoke=bool(smoke_events), **dict(counts))


def validate_materialized_graph(dataset, contract):
    """Validate the frozen SQLite graph when every recorded raw source is gone."""
    paths = [Path(item['path']) for item in contract['raw_sources']]
    present = [path.exists() for path in paths]
    if all(present):
        for path, item in zip(paths, contract['raw_sources']):
            stat = path.stat()
            if stat.st_size != item['size'] or stat.st_mtime_ns != item['mtime_ns']:
                raise ValueError(f'raw source changed: {path}')
        return 'raw_sources_verified'
    if any(present):
        raise ValueError('raw source availability is mixed; refusing materialized-only validation')

    expected = (sum(contract.get('tuning_subset', {}).get('edges_by_split', {}).values())
                or contract['counts']['raw_events'] - contract['counts']['unmapped_events'])
    db = connect(dataset)
    try:
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('materialized graph quick_check failed')
        edges = db.execute('SELECT count(*) FROM edges').fetchone()[0]
        run_events = db.execute('SELECT coalesce(sum(events),0) FROM runs').fetchone()[0]
        missing_context = db.execute('SELECT count(*) FROM edges WHERE context IS NULL').fetchone()[0]
    finally:
        db.close()
    if edges != expected or run_events != expected:
        raise ValueError(f'materialized graph count mismatch: edges={edges}, runs={run_events}, expected={expected}')
    if contract['counts'].get('events_without_observed_snapshot') == 0 and missing_context:
        raise ValueError(f'materialized graph lost observed snapshot contexts: {missing_context}')
    return 'materialized_graph_verified_raw_sources_unavailable'


def validate(dataset, model_dir, *, expected_source_root=SOURCE):
    contract = json.loads((dataset / 'dataset_contract.json').read_text())
    if contract['schema'] != SCHEMA or Path(contract['source_root']).resolve() != Path(expected_source_root).resolve():
        raise ValueError('not the locked historical B dataset; no fallback is permitted')
    if digest(model_dir / 'model.pt') != contract['association_sha256']:
        raise ValueError('A checkpoint changed: re-prepare into a NEW directory')
    expected_score = contract.get('association_score_contract')
    if expected_score:
        actual_score = score_contract(model_dir)
        if actual_score != expected_score:
            raise ValueError('A v4 BCE score contract changed: re-prepare into a NEW directory')
        expected_metadata = contract.get('association_score_metadata_sha256')
        metadata_path = Path(model_dir) / SCORE_METADATA
        actual_metadata = digest(metadata_path) if metadata_path.is_file() else None
        if actual_metadata != expected_metadata:
            raise ValueError('A score metadata changed: re-prepare into a NEW directory')
    if digest(contract['gt_path']) != contract['gt_sha256']: raise ValueError('GT changed since preparation')
    if 'association_actor_policy' in contract:
        state=torch.load(model_dir/'model.pt',map_location='cpu',weights_only=False)
        if contract['association_actor_policy']!=state.get('prefix_actor_policy','mapped_source_v1'):
            raise ValueError('A training and B annotation actor policies differ')
    selector = contract.get('association_event_selector')
    if selector and digest(selector['path']) != selector['sha256']:
        raise ValueError('event selector changed since annotation')
    contract = dict(contract)
    contract['source_validation'] = validate_materialized_graph(dataset, contract)
    return contract


def fork(dataset, output, model_dir):
    """Copy an immutable graph/GT dataset into a fresh A-specific cache directory."""
    dataset, output, model_dir = Path(dataset), Path(output), Path(model_dir)
    if output.exists(): raise ValueError(f'refusing to overwrite: {output}')
    contract = json.loads((dataset / 'dataset_contract.json').read_text())
    if contract.get('schema') != SCHEMA or Path(contract.get('source_root', '')).resolve() != SOURCE.resolve():
        raise ValueError('not the locked historical B dataset; no fallback is permitted')
    if digest(contract['gt_path']) != contract['gt_sha256']: raise ValueError('GT changed since source preparation')
    validate_materialized_graph(dataset, contract)
    score = score_contract(model_dir)
    output.mkdir(parents=True)
    source_db, output_db = connect(dataset), sqlite3.connect(output / 'graph.sqlite')
    try:
        source_db.backup(output_db)
        output_db.execute('DELETE FROM association')
        output_db.commit()
    finally:
        source_db.close(); output_db.close()
    metadata_path = model_dir / SCORE_METADATA
    contract.update({'association_model': str(model_dir.resolve()),
                     'association_sha256': digest(model_dir / 'model.pt'),
                     'association_score_contract': score,
                     'association_score_metadata_sha256': digest(metadata_path) if metadata_path.is_file() else None,
                     'association_cache': 'empty fresh cache for frozen A',
                     'forked_from': str(dataset.resolve())})
    contract.pop('association_inference_score', None)
    contract.pop('association_prefix', None)
    contract.pop('association_event_selector', None)
    contract.pop('association_actor_policy',None)
    contract.pop('association_command_view',None)
    dump(output / 'dataset_contract.json', contract)
    progress(output, phase='forked', source_dataset=str(dataset.resolve()), association_rows=0)


def load_thread_filter(path, dataset):
    if path is None:
        return frozenset(), None
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    if Path(value['source']).resolve() != Path(dataset).resolve():
        raise ValueError('thread filter belongs to a different dataset')
    if value['source_contract_sha256'] != digest(Path(dataset) / 'dataset_contract.json'):
        raise ValueError('thread filter was built for a different dataset contract')
    edges = value['edge_ids']
    if len(edges) != len(set(edges)):
        raise ValueError('duplicate edge ID in thread filter')
    return frozenset(edges), {'path': str(path), 'sha256': digest(path),
                               'edges_removed': len(edges), 'policy': value['policy']}


def load_permission_admission(path, dataset):
    if path is None:
        return None, None
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    if Path(value['dataset']).resolve() != Path(dataset).resolve():
        raise ValueError('permission admission belongs to a different dataset')
    if value['dataset_contract_sha256'] != digest(Path(dataset) / 'dataset_contract.json'):
        raise ValueError('permission admission belongs to a different dataset contract')
    edges = value['edge_ids']
    if len(edges) != len(set(edges)) or value['policy'] != 'current_command_and_top_weight_resource_verb_match':
        raise ValueError('invalid permission admission sidecar')
    return frozenset(edges), {'path': str(path), 'sha256': digest(path),
                              'admitted_edges': len(edges), 'policy': value['policy']}


def migrate(dataset):
    """Preserve a v1 global-attention cache, then create the v2 cache empty.

    Edge mapping, time-valid snapshots, raw hashes and GT are unchanged. This
    is intentionally a schema migration rather than silently reusing a cache
    whose attention cannot represent a_kij.
    """
    contract_path = dataset / 'dataset_contract.json'
    contract = json.loads(contract_path.read_text())
    if Path(contract.get('source_root', '')).resolve() != SOURCE.resolve():
        raise ValueError('not the locked historical B dataset')
    db = connect(dataset, readonly=False)
    try:
        columns = {row[1] for row in db.execute('PRAGMA table_info(association)')}
        if contract.get('schema') == SCHEMA and 'weights' in columns:
            return {'status': 'already_migrated', 'cache_rows': db.execute('SELECT count(*) FROM association').fetchone()[0]}
        if contract.get('schema') != 'historical-orthrus-node-v1' or 'weights' in columns:
            raise ValueError('unsupported association-cache schema; refusing implicit conversion')
        old_rows = db.execute('SELECT count(*) FROM association').fetchone()[0]
        db.execute('ALTER TABLE association RENAME TO association_global_only_v1')
        db.execute('''CREATE TABLE association (edge INTEGER PRIMARY KEY, vector BLOB,
          probabilities BLOB, weights BLOB, support REAL)''')
        db.commit()
    finally:
        db.close()
    backup = dataset / 'dataset_contract.global_only_v1.json'
    if not backup.exists(): backup.write_text(contract_path.read_text())
    contract['schema'] = SCHEMA
    contract['association_cache'] = 'card-specific q_ki and q_ki*a_kij; frozen A v5'
    contract['previous_association_cache'] = {'table': 'association_global_only_v1', 'rows': old_rows,
                                              'reason': 'global event attention does not implement card-specific a_kij'}
    dump(contract_path, contract)
    progress(dataset, phase='association_cache_migrated', preserved_global_only_rows=old_rows, new_rows=0)
    return {'status': 'migrated', 'preserved_global_only_rows': old_rows}


class FrozenAssociation:
    def __init__(self, model_dir, event_selector=None):
        model_dir = Path(model_dir)
        state = torch.load(model_dir / 'model.pt', map_location='cpu', weights_only=False)
        if state.get('feature_version') != 'v5': raise ValueError('this adapter requires the frozen v5 input schema')
        self.state = state; self.dim = state['dim']; self.score = score_contract(model_dir, state)
        self.actor_policy=state.get('prefix_actor_policy','mapped_source_v1')
        if self.actor_policy not in ACTOR_POLICIES: raise ValueError('unknown trained A actor policy')
        if state.get('score_version')=='fine_local_null_v1':
            from fine_permission_score import FinePermissionGraph
            self.graph = FinePermissionGraph(len(state['static_vocab']), self.dim).eval()
        else:
            from semantic_static_encoder import graph_from_state
            self.graph = graph_from_state(state).eval()
        self.sequence = SysdigSequenceEncoder(len(state['event_vocab']), self.dim).eval()
        self.graph.load_state_dict(state['graph_encoder']); self.sequence.load_state_dict(state['sysdig_encoder'])
        self.graph.requires_grad_(False); self.sequence.requires_grad_(False)
        self.event_selector = None
        if event_selector is not None:
            selector = torch.load(event_selector, map_location='cpu', weights_only=False)
            if Path(selector['frozen_a']).resolve() != model_dir.resolve():
                raise ValueError('event selector was trained for a different frozen A checkpoint')
            self.event_selector = nn.Linear(self.dim, self.dim, bias=False).eval()
            self.event_selector.load_state_dict(selector['projection'])
            self.event_selector.requires_grad_(False)

    @torch.no_grad()
    def encode_context(self, cards):
        """Encode every valid card and its six atomic permission units once."""
        if not cards:
            return torch.empty(0, self.dim), torch.empty(0, 6, self.dim)
        if self.state.get('static_encoder_version') == 'minilm_shared_projection_v1':
            if any(token not in self.state['static_vocab'] for row in cards for token in static_tokens(row['capability'])):
                raise ValueError('semantic static registry lacks a token; refusing silent UNK fallback')
        vectors = self.graph(*graph_batch([x['capability'] for x in cards], self.state['static_vocab'], torch.device('cpu')))
        packed, offsets = [], []
        for card in cards:
            for token in unit_tokens(card['capability']):
                offsets.append(len(packed)); packed += ids([token], self.state['static_vocab'])
        units = self.graph.embedding(torch.tensor(packed), torch.tensor(offsets)).reshape(len(cards), 6, -1)
        return vectors, F.normalize(units, dim=-1)

    @torch.no_grad()
    def encode_events(self, episodes):
        x, offsets, lengths = sequence_batch(episodes, self.state['event_vocab'], torch.device('cpu'))
        vectors, states, mask, _ = self.sequence(x, offsets, lengths, return_events=True)
        return vectors, states, mask, lengths

    @torch.no_grad()
    def edge_evidence(self, z, units, vector, states, mask, length, previous_q=None):
        """Use A's frozen BCE logit, optionally recentered by validation; keep attention unchanged."""
        if not len(z):
            return torch.zeros(self.dim), torch.empty(0), torch.empty(0), 0.0, torch.zeros(self.dim), 0.0
        states, mask = states[:length], mask[:length]
        similarity = torch.einsum('kud,ld->kul', units, states)
        # This is the training BCE score for one causal prefix chunk.  Local
        # unit-event similarity remains below solely to compute a_kij.
        score = (z @ vector) / self.score['temperature']
        if self.state.get('score_version')=='fine_local_null_v1':
            from fine_permission_score import late_score
            score=late_score(z,units,states[None],mask[None],self.graph.null_evidence,self.score['temperature'])[:,0]
        logit = score * self.score['evidence_scale'] + self.score['evidence_bias']
        q = torch.sigmoid(logit - self.score.get('validation_logit_threshold', 0.))
        if 'validation_logit_threshold' in self.score: q = q.masked_fill(logit < self.score['validation_logit_threshold'], 0.)
        if self.state.get('score_version')=='fine_local_null_v1':
            from fine_permission_score import late_attention
            attention=late_attention(z,units,states,mask,self.score['temperature'])
        elif self.event_selector is None:
            event_scores = similarity.max(dim=1).values
            attention = torch.softmax(event_scores.masked_fill(~mask[None], -1e9), dim=1)
        else:
            event_scores = 10.0 * (z @ F.normalize(self.event_selector(states), dim=-1).T)
            attention = torch.softmax(event_scores.masked_fill(~mask[None], -1e9), dim=1)
        evidence_q = q if previous_q is None else (q - previous_q).clamp_min(0.)
        weight = evidence_q * attention[:, length - 1]
        top = int(weight.argmax())
        return ((weight[:, None] * z).sum(0), q, weight, float(attention[:, length - 1].max()),
                z[top], float(q[top]))


def distribution(values):
    """Small, JSON-safe summary used only for benign diagnostics."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {'count': 0}
    return {'count': int(len(values)), 'mean': float(values.mean()), 'median': float(np.median(values)),
            'p90': float(np.quantile(values, .90)), 'p95': float(np.quantile(values, .95)),
            'p99': float(np.quantile(values, .99)), 'max': float(values.max())}


def prefix_diagnose(dataset, model_dir, output, batch_size=128):
    """Read-only benign prefix diagnostics; no GT or test run is opened."""
    dataset, output = Path(dataset), Path(output)
    if output.exists(): raise ValueError(f'refusing to overwrite: {output}')
    validate(dataset, model_dir)
    model = FrozenAssociation(model_dir)
    db = connect(dataset)
    values = defaultdict(lambda: defaultdict(list)); counters = Counter()
    try:
        for run, in db.execute("SELECT run FROM runs WHERE split IN ('train','val') ORDER BY run"):
            contexts = {i: json.loads(cards) for i, cards in db.execute('SELECT id,cards FROM contexts WHERE run=?', (run,))}
            streams, pending, cache = {}, [], {}
            def record(bucket, q, attention, weight, combined):
                item = values[bucket]
                item['q'].extend(q.tolist()); item['max_q'].append(float(q.max())); item['sum_q'].append(float(q.sum()))
                item['active_q_gt_02'].append(int((q > .2).sum())); item['active_q_gt_05'].append(int((q > .5).sum()))
                item['current_attention'].extend(attention.tolist()); item['sum_w'].append(float(weight.sum()))
                item['max_w'].append(float(weight.max())); item['r_norm'].append(float(combined.norm()))
                counters[(bucket, 'edges')] += 1
            def flush():
                if not pending: return
                vectors, states, masks, lengths = model.encode_events([item[1] for item in pending])
                for i, (_, _, context, relation, length) in enumerate(pending):
                    if context not in cache: cache[context] = model.encode_context(contexts.get(context, []))
                    z, units = cache[context]
                    if not len(z):
                        counters[('all', 'no_cards')] += 1; counters[(f'length_{length}', 'no_cards')] += 1
                        counters[(f'relation_{relation}', 'no_cards')] += 1
                        continue
                    combined, q, weight, _, _, _ = model.edge_evidence(z, units, vectors[i], states[i], masks[i], int(lengths[i]))
                    prefix_states, prefix_mask = states[i, :int(lengths[i])], masks[i, :int(lengths[i])]
                    similarity = torch.einsum('kud,ld->kul', units, prefix_states)
                    attention = torch.softmax(similarity.max(dim=1).values.masked_fill(~prefix_mask[None], -1e9), dim=1)[:, int(lengths[i]) - 1].numpy()
                    record('all', q, attention, weight, combined)
                    record(f'length_{length}', q, attention, weight, combined)
                    record(f'relation_{relation}', q, attention, weight, combined)
                    record(f'length_{length}__relation_{relation}', q, attention, weight, combined)
                pending.clear()
            cursor = db.execute('''SELECT e.id,e.src,e.relation,e.dynamic,e.context,e.dst
                                   FROM edges e WHERE e.run=? ORDER BY e.ts,e.line''', (run,))
            for edge, actor, relation, dynamic, context, dst_actor in cursor:
                actor=permission_event_actor(actor,dst_actor,RELATIONS[relation],model.actor_policy)
                dynamic = json.loads(dynamic)
                if dynamic['process_family'] == 'runc':
                    counters[('all', 'runc_skipped')] += 1; continue
                stream = streams.setdefault(actor, CausalPermissionPrefix())
                prefix = stream.append(dynamic)
                pending.append((edge, {'sysdig_support': prefix}, context, RELATIONS[relation], len(prefix)))
                if len(pending) >= batch_size: flush()
            flush()
            print(json.dumps({'phase': 'prefix_diagnose', 'run': run, 'edges': counters[('all', 'edges')]}, sort_keys=True), flush=True)
    finally:
        db.close()
    output.mkdir(parents=True)
    report = {'model_score_contract': model.score, 'scope': 'benign train and validation only; no test/GT read',
              'prefix_actor_policy': model.actor_policy,
              'prefix_reset': 'same policy-owned actor 32-event causal prefix with recent observed resource anchor as annotation',
              'definitions': {'q': 'sigmoid(scale*(z@v_prefix/temperature)+bias)',
                              'attention': 'per-card softmax over prefix unit-event similarity',
                              'weight': 'q * current-event attention', 'r': 'sum_k weight_k * z_k'},
              'all': {key: distribution(value) for key, value in values['all'].items()},
              'by_prefix_length': {str(length): {key: distribution(value) for key, value in values[f'length_{length}'].items()}
                                   for length in range(1, 33)},
              'by_relation': {relation: {key: distribution(value) for key, value in values[f'relation_{relation}'].items()}
                              for relation in RELATIONS},
              'by_prefix_length_relation': {str(length): {relation: {key: distribution(value) for key, value in values[f'length_{length}__relation_{relation}'].items()}
                                                                  for relation in RELATIONS}
                                            for length in range(1, 33)},
              'counters': {f'{key[0]}::{key[1]}': int(value) for key, value in counters.items()}}
    dump(output / 'prefix_diagnostics.json', report)
    with (output / 'prefix_length.tsv').open('w') as handle:
        handle.write('prefix_length\tedges\tmean_r_norm\tp95_r_norm\tmean_max_q\tmean_current_attention\n')
        for length in range(1, 33):
            item = report['by_prefix_length'][str(length)]
            def get(name, field): return item.get(name, {}).get(field, '')
            handle.write(f'{length}\t{get("r_norm", "count")}\t{get("r_norm", "mean")}\t{get("r_norm", "p95")}\t{get("max_q", "mean")}\t{get("current_attention", "mean")}\n')
    progress(output, phase='prefix_diagnostics_complete', edges=report['all'].get('r_norm', {}).get('count', 0))


def extend_association_cache(db, dataset):
    """Add top-card evidence fields without changing existing frozen A values."""
    columns = {row[1] for row in db.execute('PRAGMA table_info(association)')}
    if 'top_vector' not in columns:
        db.execute('ALTER TABLE association ADD COLUMN top_vector BLOB')
        db.execute('ALTER TABLE association ADD COLUMN top_probability REAL')
        db.commit()
        contract_path = dataset / 'dataset_contract.json'
        contract = json.loads(contract_path.read_text())
        contract['association_cache'] = 'card-specific q_ki and q_ki*a_kij; top locally-attended card retained for B'
        dump(contract_path, contract)


def association_event_view(dynamic, src_attrs, dst_attrs, relation, command_view):
    if command_view=='stored_v1':
        return dynamic
    if command_view!='recorded_command_v1':
        raise ValueError('unknown A command input view')
    return recorded_command_terms(dynamic, dst_attrs if relation=='CLONE' else src_attrs)


def annotate(dataset, model_dir, batch_size=128, force=False, incremental_evidence=False, require_resource_evidence=False, event_selector=None, process_level_permission=False, require_owned_card=False, actor_policy='mapped_source_v1', command_view='stored_v1', *, expected_source_root=SOURCE):
    if command_view not in ('stored_v1','recorded_command_v1'):
        raise ValueError('unknown A command input view')
    if process_level_permission and (incremental_evidence or event_selector):
        raise ValueError('process-level permission is an isolated frozen-A q aggregation')
    validate(dataset, model_dir, expected_source_root=expected_source_root)
    model = FrozenAssociation(model_dir, event_selector)
    if model.actor_policy!=actor_policy:
        raise ValueError('requested B prefix actor policy differs from trained A')
    db = connect(dataset, readonly=False)
    db.execute('PRAGMA busy_timeout=60000')  # Let short read-only progress queries finish before committing cache batches.
    if require_owned_card and db.execute("SELECT 1 FROM edges WHERE json_extract(dynamic, '$.pod_uid') != '' LIMIT 1").fetchone() is None:
        db.close()
        raise ValueError('owned-card attribution needs observed Pod UID in prepared edges; this graph discarded it')
    contract_path = Path(dataset) / 'dataset_contract.json'
    contract = json.loads(contract_path.read_text())
    cache_rows = db.execute('SELECT count(*) FROM association').fetchone()[0]
    requested_vector = 'bounded_q_weighted_process_context' if process_level_permission else 'current_event_q_attention'
    if cache_rows and not force and (contract.get('association_prefix') != 'causal_resource_anchor_v1'
                                      or contract.get('association_actor_policy','mapped_source_v1')!=actor_policy
                                      or contract.get('association_command_view','stored_v1')!=command_view
                                      or contract.get('association_observability_gate') != require_resource_evidence
                                      or contract.get('association_actor_ownership_gate', False) != require_owned_card
                                      or contract.get('association_vector', 'current_event_q_attention') != requested_vector):
        db.close()
        raise ValueError('association cache uses a different prefix/gate/input view; fork a new dataset or rerun with --force')
    extend_association_cache(db, dataset)
    if force:
        db.execute('DELETE FROM association'); db.commit()
    contract_path = Path(dataset) / 'dataset_contract.json'
    contract = json.loads(contract_path.read_text())
    contract['association_prefix'] = 'causal_resource_anchor_v1'
    contract['association_actor_policy']=actor_policy
    contract['association_command_view']=command_view
    contract['association_observability_gate'] = require_resource_evidence
    contract['association_actor_ownership_gate'] = require_owned_card
    contract['association_vector'] = requested_vector
    contract['association_event_selector'] = ({'path': str(Path(event_selector).resolve()), 'sha256': digest(event_selector)}
                                              if event_selector else None)
    score_kind = 'validation-recentered BCE logit' if 'validation_logit_threshold' in model.score else 'raw BCE probability'
    contract['association_cache'] = (f'card-specific {score_kind} q_ki and max(0,q_ki-q_ki_previous)*a_kij; frozen A'
                                     if incremental_evidence else f'card-specific {score_kind} q_ki and q_ki*a_kij; frozen A')
    if event_selector: contract['association_cache'] += '; weak-MIL event selector'
    if process_level_permission: contract['association_cache'] += '; vector=sum(q*z)/max(1,sum(q)), no event attention'
    contract['association_inference_score'] = model.score
    metadata_path = Path(model_dir) / SCORE_METADATA
    contract['association_score_contract'] = model.score
    contract['association_score_metadata_sha256'] = digest(metadata_path) if metadata_path.is_file() else None
    dump(contract_path, contract)
    print(json.dumps({'phase': 'association_score_contract', **model.score}, sort_keys=True), flush=True)
    total = db.execute('SELECT count(*) FROM edges').fetchone()[0]
    for run, in db.execute('SELECT run FROM runs ORDER BY run').fetchall():
        # Replaying prefixes makes resume deterministic, even if the last batch
        # was interrupted. The DB primary key prevents duplicate annotations.
        streams = {}; pending = []; cache = {}; previous_q = {}; previous_context = {}
        contexts = {i: json.loads(cards) for i, cards in db.execute('SELECT id,cards FROM contexts WHERE run=?', (run,))}
        def flush():
            if not pending: return
            vectors, states, masks, lengths = model.encode_events([p[1] for p in pending])
            values = []
            for i, (edge, _, context, actor, observable, pod_uid) in enumerate(pending):
                if context not in cache: cache[context] = model.encode_context(contexts.get(context, []))
                prior = previous_q.get(actor) if incremental_evidence and previous_context.get(actor) == context else None
                z, units = cache[context]
                allowed = owned_card_indices(contexts.get(context, []), pod_uid) if require_owned_card else list(range(len(z)))
                if allowed:
                    selected_prior = prior[allowed] if prior is not None else None
                    combined, selected_q, selected_weight, support, top_vector, top_probability = model.edge_evidence(
                        z[allowed], units[allowed], vectors[i], states[i], masks[i], int(lengths[i]), selected_prior)
                    q, weight = torch.zeros(len(z)), torch.zeros(len(z))
                    q[allowed], weight[allowed] = selected_q, selected_weight
                else:
                    combined, q, weight = torch.zeros(model.dim), torch.zeros(len(z)), torch.zeros(len(z))
                    support, top_vector, top_probability = 0.0, torch.zeros(model.dim), 0.0
                if process_level_permission and len(q):
                    combined = (q[:, None] * z).sum(0) / q.sum().clamp_min(1.0)
                if not allowed or (require_resource_evidence and not observable):
                    combined, weight, top_vector = torch.zeros_like(combined), torch.zeros_like(weight), torch.zeros_like(top_vector)
                    support, top_probability = 0.0, 0.0
                    previous_q.pop(actor, None); previous_context.pop(actor, None)
                else:
                    previous_q[actor], previous_context[actor] = q, context
                values.append((edge, combined.numpy().astype('<f2').tobytes(), q.numpy().astype('<f2').tobytes(), weight.numpy().astype('<f2').tobytes(), support,
                               top_vector.numpy().astype('<f2').tobytes(), top_probability))
            db.executemany('''INSERT INTO association(edge,vector,probabilities,weights,support,top_vector,top_probability)
                              VALUES (?,?,?,?,?,?,?) ON CONFLICT(edge) DO UPDATE SET
                              vector=excluded.vector, probabilities=excluded.probabilities, weights=excluded.weights,
                              support=excluded.support, top_vector=excluded.top_vector, top_probability=excluded.top_probability''', values)
            db.commit(); pending.clear()
        for edge, actor, dynamic, context, done, top_done, dst_actor, relation, src_attrs, dst_attrs in db.execute('''SELECT e.id,e.src,e.dynamic,e.context,a.edge,a.top_vector,e.dst,e.relation,e.src_attrs,e.dst_attrs
                  FROM edges e LEFT JOIN association a ON a.edge=e.id WHERE e.run=? ORDER BY e.ts,e.line''', (run,)):
            dynamic = json.loads(dynamic)
            actor=permission_event_actor(actor,dst_actor,RELATIONS[relation],actor_policy)
            if dynamic['process_family'] == 'runc':
                if done is None or top_done is None:
                    db.execute('''INSERT INTO association(edge,vector,probabilities,weights,support,top_vector,top_probability)
                                  VALUES (?,?,?,?,?,?,?) ON CONFLICT(edge) DO UPDATE SET top_vector=excluded.top_vector, top_probability=excluded.top_probability''',
                               (edge, np.zeros(model.dim, dtype='<f2').tobytes(), b'', b'', 0.0, np.zeros(model.dim, dtype='<f2').tobytes(), 0.0))
                continue
            if command_view!='stored_v1':
                dynamic=association_event_view(dynamic,json.loads(src_attrs),json.loads(dst_attrs),RELATIONS[relation],command_view)
            pod_uid = dynamic.get('pod_uid') or ''
            actor_key = (actor, pod_uid) if require_owned_card else actor
            stream = streams.setdefault(actor_key, CausalPermissionPrefix())
            prefix = stream.append(dynamic)
            if done is None or top_done is None:
                observable = any(term.startswith('cmd_resource=') for item in prefix for term in item['semantic_terms'])
                pending.append((edge, {'sysdig_support': prefix}, context, actor_key, observable, pod_uid))
            if len(pending) >= batch_size: flush()
        flush(); db.commit()
        count = db.execute('SELECT count(*) FROM association').fetchone()[0]
        progress(dataset, phase='association_annotation', run=run, completed=count, total=total)
    count = db.execute('SELECT count(*) FROM association').fetchone()[0]
    if count != total: raise ValueError(f'incomplete annotation: {count}/{total}')
    db.close(); progress(dataset, phase='association_complete', completed=count, total=total)


class Sentences:
    """Re-iterable disk corpus: only observed benign training attributes."""
    def __init__(self, dataset, excluded=frozenset(), command_context=False):
        self.dataset, self.excluded, self.command_context = dataset, excluded, command_context
    def __iter__(self):
        db = connect(self.dataset)
        try:
            for edge, left, right in db.execute('''SELECT e.id,src_attrs,dst_attrs FROM edges e JOIN runs r ON r.run=e.run
                                            WHERE r.split='train' ORDER BY e.run,e.ts,e.line'''):
                if edge not in self.excluded:
                    yield tokens(json.loads(left), self.command_context); yield tokens(json.loads(right), self.command_context)
        finally: db.close()


def edge_loss(logits, target, inference=False, weight=None):
    # Keep inference scores as raw NLL; benign-only balancing changes training,
    # not the anomaly-score scale used by validation calibration.
    return F.cross_entropy(logits, target, reduction='none',
                           weight=None if inference or weight is None else weight.to(logits.device))


def relation_balance(dataset):
    db = connect(dataset)
    try:
        counts = np.zeros(len(RELATIONS), dtype=np.float32)
        for relation, count in db.execute("SELECT relation,count(*) FROM edges JOIN runs USING(run) WHERE split='train' GROUP BY relation"):
            counts[relation] = count
    finally:
        db.close()
    if not np.all(counts):
        raise ValueError('cannot balance a missing benign relation class')
    weights = np.sqrt(counts.sum() / counts)
    return torch.from_numpy(weights / weights.mean())


def permission_context(node_count, edge_index, residual, source_only, target_residual=None, history_sources=None):
    """Capabilities belong to the initiating process, not file or network targets."""
    if source_only and history_sources is None:
        raise ValueError('source-only permission requires original event sources, not neighbor direction')
    endpoints = history_sources if source_only else edge_index.reshape(-1)
    values = residual if source_only else (residual.repeat(2, 1) if target_residual is None
                                           else torch.cat((residual, target_residual)))
    context = torch.zeros((node_count, residual.size(1)), dtype=residual.dtype, device=residual.device)
    counts = torch.zeros((node_count, 1), dtype=residual.dtype, device=residual.device)
    context.index_add_(0, endpoints, values)
    counts.index_add_(0, endpoints, torch.ones((len(endpoints), 1), dtype=residual.dtype, device=residual.device))
    return context / counts.clamp_min_(1.)


def confidence_weighted_permission_context(node_count, edge_index, residual, confidence):
    """Aggregate permission semantics at their owning source process only."""
    endpoints = edge_index[0]
    confidence = confidence.clamp(0., 1.).reshape(-1, 1)
    semantic = torch.zeros((node_count, residual.size(1)), dtype=residual.dtype, device=residual.device)
    evidence = torch.zeros((node_count, 1), dtype=residual.dtype, device=residual.device)
    degree = torch.zeros((node_count, 1), dtype=residual.dtype, device=residual.device)
    semantic.index_add_(0, endpoints, residual * confidence)
    evidence.index_add_(0, endpoints, confidence)
    degree.index_add_(0, endpoints, torch.ones_like(confidence))
    return semantic / evidence.clamp_min_(1e-6), evidence / degree.clamp_min_(1.)


class NodeDetector(nn.Module):
    def __init__(self, attribute_dim, permission_dim, hidden=128, heads=8, dropout=0.5, aware=False, gate_bias=-2., preserve_observed_attributes=False, permission_source_only=False, endpoint_specific_permission=False, relation_weights=None, confidence_aware_permission=False, edge_conditioned_permission=False, edge_residual_penalty=0., edge_permission_source_owned_scores=False, history_edge_permission=False, history_edge_attention=False, history_edge_film=False, prior_source_permission=False, permission_residual_cap_ratio=0., behavior_target_prediction=False, shuffle_prior_permission=False, prior_source_owned_scores=False, causal_target_prediction=False, prior_concat_fusion=False):
        super().__init__()
        self.aware=bool(aware)
        self.preserve_observed_attributes = preserve_observed_attributes
        self.permission_source_only = permission_source_only
        self.endpoint_specific_permission = endpoint_specific_permission
        self.confidence_aware_permission = confidence_aware_permission
        # ``aware`` distinguishes the runtime-only control from the treatment.
        # Never instantiate or consume a permission adapter in the control.
        self.edge_conditioned_permission = bool(aware and edge_conditioned_permission)
        # The control receives the same edge-feature width, but all-zero
        # permission features.  Only the treatment owns W_p.
        self.history_edge_feature_layout = bool(history_edge_permission)
        self.history_edge_permission = bool(aware and history_edge_permission)
        self.history_edge_attention_layout = bool(history_edge_attention)
        self.history_edge_attention = bool(aware and history_edge_attention)
        self.history_edge_film_layout = bool(history_edge_film)
        self.history_edge_film = bool(aware and history_edge_film)
        # Decoder-local, strictly prior source context: never target or persistent state.
        self.prior_source_permission = bool(aware and prior_source_permission)
        self.prior_source_owned_scores = bool(self.prior_source_permission and prior_source_owned_scores)
        self.permission_residual_cap_ratio = float(permission_residual_cap_ratio)
        self.edge_residual_penalty = float(edge_residual_penalty)
        self.edge_permission_source_owned_scores = bool(self.edge_conditioned_permission and edge_permission_source_owned_scores)
        self.relation_weights = relation_weights
        self.src_linear = nn.Linear(attribute_dim, hidden)
        self.dst_linear = nn.Linear(attribute_dim, hidden)
        edge_dim = len(RELATIONS) + (hidden if self.history_edge_feature_layout else 0)
        encoder = PermissionAttentionGraphTransformer if (self.history_edge_attention_layout or self.history_edge_film_layout) else GraphTransformer
        self.encoder = encoder(hidden, hidden // heads, hidden, edge_dim, dropout, nn.ReLU(), heads)
        self.decoder = EdgeTypeDecoder(hidden, len(RELATIONS),
                                       lambda logits, target, inference: edge_loss(logits, target, inference, relation_weights),
                                       dropout, 2, nn.ReLU())
        # Keep ORTHRUS's relation edge feature intact.  Permission semantics
        # condition the historical endpoint states instead of being coerced
        # into a four-way syscall-relation pseudo-label.
        # The edge-conditioned arm intentionally does not create a node
        # residual. Its permission context belongs only to the current source
        # actor's edge prediction and is not written to graph history.
        self.permission = nn.Linear(permission_dim, hidden, bias=False) if aware and not (self.edge_conditioned_permission or self.history_edge_permission or self.history_edge_attention or self.history_edge_film or self.prior_source_permission) else None
        self.target_permission = nn.Linear(permission_dim, hidden, bias=False) if self.permission is not None and endpoint_specific_permission else None
        self.gate = nn.Linear(hidden * 2 + int(confidence_aware_permission), hidden) if self.permission is not None else None
        self.edge_permission = nn.Linear(permission_dim, hidden, bias=False) if self.edge_conditioned_permission else None
        self.history_edge_projection = (nn.Linear(permission_dim, hidden, bias=False)
                                        if self.history_edge_permission else None)
        self.history_attention_bias = (nn.Linear(permission_dim, heads, bias=False)
                                       if self.history_edge_attention else None)
        self.history_attention_bias2 = (nn.Linear(permission_dim, 1, bias=False)
                                        if self.history_edge_attention else None)
        self.history_message_film = (nn.Linear(permission_dim, hidden * 4, bias=False)
                                     if self.history_edge_film else None)
        self.edge_gate = nn.Linear(hidden * 3, 1) if self.edge_conditioned_permission else None
        self.edge_adapter = nn.Linear(hidden, len(RELATIONS), bias=False) if self.edge_conditioned_permission else None
        self.prior_permission = nn.Linear(permission_dim, hidden, bias=False) if self.prior_source_permission else None
        self.prior_concat_fusion = bool(prior_concat_fusion)
        if self.prior_concat_fusion and not self.prior_source_permission:
            raise ValueError('concat fusion requires permission prior-source mode')
        self.prior_gate = nn.Linear(hidden * 2, hidden) if self.prior_source_permission and not self.prior_concat_fusion else None
        self.prior_concat = nn.Linear(hidden * 2, hidden) if self.prior_concat_fusion else None
        self.causal_target_prediction = bool(causal_target_prediction)
        self.behavior_head = (nn.Linear(hidden + len(RELATIONS) if causal_target_prediction else hidden * 2, attribute_dim)
                              if behavior_target_prediction or causal_target_prediction else None)
        self.shuffle_prior_permission = bool(aware and shuffle_prior_permission)
        self.last_conditioning = None
        self.last_runtime_losses = None
        self.capture_source = False
        self.last_runtime_source = None
        if self.permission is not None:
            nn.init.zeros_(self.permission.weight)
            if self.target_permission is not None:
                nn.init.zeros_(self.target_permission.weight)
            # Start conservative: benign runtime state dominates until data
            # supports admitting a permission-semantic residual.
            nn.init.constant_(self.gate.bias, gate_bias)
        if self.edge_permission is not None:
            # Zero makes the initial conditioned decoder exactly runtime-only;
            # the nonzero adapter still supplies a gradient to this projection.
            nn.init.zeros_(self.edge_permission.weight)
            nn.init.constant_(self.edge_gate.bias, gate_bias)
        if self.prior_permission is not None:
            # Starts exactly as runtime; benign training must earn this residual.
            nn.init.zeros_(self.prior_permission.weight)
            if self.prior_gate is not None: nn.init.constant_(self.prior_gate.bias, gate_bias)
            if self.prior_concat is not None:
                # Same initial runtime prediction, without a learned gate.
                with torch.no_grad():
                    self.prior_concat.weight[:, :hidden].copy_(torch.eye(hidden))
                    self.prior_concat.bias.zero_()
        if self.history_edge_projection is not None:
            # At initialization the treatment exactly reduces to the runtime
            # graph; benign training learns only the history-edge residual.
            nn.init.zeros_(self.history_edge_projection.weight)
        if self.history_attention_bias is not None:
            # Zero means the treatment starts as the identical runtime graph.
            nn.init.zeros_(self.history_attention_bias.weight)
            nn.init.zeros_(self.history_attention_bias2.weight)
        if self.history_message_film is not None:
            # Identity FiLM at start: (1 + tanh(0)) * message + 0.
            nn.init.zeros_(self.history_message_film.weight)

    def add_behavior_loss(self, relation_loss, source, target, target_attributes, relations):
        if self.behavior_head is None:
            return relation_loss
        if target_attributes is None:
            raise ValueError('behavior target is required for joint prediction')
        context = (torch.cat((source, F.one_hot(relations, len(RELATIONS)).float()), dim=-1)
                   if self.causal_target_prediction else torch.cat((source, target), dim=-1))
        predicted = self.behavior_head(context)
        present = target_attributes.norm(dim=-1) > 0
        # ponytail: cosine regression is a pilot; upgrade only if target surprise proves useful.
        behavior_loss = (1. - F.cosine_similarity(predicted, target_attributes, dim=-1)) * present
        return relation_loss + behavior_loss

    def forward(self, node_attrs, edge_index, history_relations, history_permissions, history_confidence, current_permissions, src, dst, targets, history_sources=None, target_attributes=None):
        edge_features = F.one_hot(history_relations, len(RELATIONS)).float()
        if self.history_edge_feature_layout:
            history_residual = (self.history_edge_projection(history_permissions)
                                if self.history_edge_projection is not None
                                else edge_features.new_zeros((len(history_relations), self.src_linear.out_features)))
            edge_features = torch.cat((edge_features, history_residual), dim=-1)
        x = self.src_linear(node_attrs) + self.dst_linear(node_attrs)
        if self.permission is not None:
            # Only historical edges are supplied by LastNeighborLoader.  Mean
            # aggregation prevents a busy node from receiving a larger static
            # residual merely because it has more benign system activity.
            residual = self.permission(history_permissions)
            if self.confidence_aware_permission:
                permission_state, confidence_state = confidence_weighted_permission_context(
                    len(x), edge_index, residual, history_confidence)
                gate = torch.sigmoid(self.gate(torch.cat((x, permission_state, confidence_state), dim=-1)))
                x = x + confidence_state * gate * permission_state
            else:
                target_residual = self.target_permission(history_permissions) if self.target_permission is not None else None
                permission_state = permission_context(len(x), edge_index, residual, self.permission_source_only, target_residual, history_sources)
                gate = torch.sigmoid(self.gate(torch.cat((x, permission_state), dim=-1)))
                x = x + gate * permission_state
        if self.history_edge_attention_layout or self.history_edge_film_layout:
            if self.history_attention_bias is None:
                attention_bias = (edge_features.new_zeros((len(history_relations), self.encoder.conv.heads)),
                                  edge_features.new_zeros((len(history_relations), 1)))
            else:
                attention_bias = (self.history_attention_bias(history_permissions),
                                  self.history_attention_bias2(history_permissions))
            message_modulation = None
            if self.history_message_film is not None:
                first_scale, first_shift, second_scale, second_shift = self.history_message_film(history_permissions).chunk(4, dim=-1)
                width = self.src_linear.out_features // self.encoder.conv.heads
                message_modulation = ((first_scale.reshape(-1, self.encoder.conv.heads, width),
                                       first_shift.reshape(-1, self.encoder.conv.heads, width)),
                                      (second_scale.reshape(-1, 1, self.src_linear.out_features),
                                       second_shift.reshape(-1, 1, self.src_linear.out_features)))
            h = self.encoder(x, edge_index, edge_features, attention_bias, message_modulation)
        else:
            h = self.encoder(x, edge_index, edge_features)
        self.last_runtime_source = h[src].detach() if self.capture_source else None
        if self.edge_permission is not None:
            permission_state = self.edge_permission(current_permissions)
            runtime_logits = self.decoder.lin_seq(torch.cat((self.decoder.lin_src(h[src]), self.decoder.lin_dst(h[dst])), dim=-1))
            gate = torch.sigmoid(self.edge_gate(torch.cat((h[src], h[dst], permission_state), dim=-1)))
            delta_logits = self.edge_adapter(permission_state)
            logits = runtime_logits + gate * delta_logits
            self.last_runtime_losses = (edge_loss(runtime_logits, targets, inference=not self.training,
                                                   weight=self.relation_weights).detach()
                                        if self.edge_permission_source_owned_scores else None)
            self.last_conditioning = {'nonzero': (current_permissions.norm(dim=-1) > 0).detach(),
                                      'permission_norm': permission_state.norm(dim=-1).detach(),
                                      'gate': gate.squeeze(-1).detach(),
                                      'adapter_norm': delta_logits.norm(dim=-1).detach()}
            loss = edge_loss(logits, targets, inference=not self.training, weight=self.relation_weights)
            if self.training and self.edge_residual_penalty:
                loss = loss + self.edge_residual_penalty * (gate * delta_logits).square().mean(dim=-1)
            return loss
        if self.prior_permission is not None:
            permission_state = self.prior_permission(current_permissions)
            if self.prior_concat is not None:
                conditioned_src = self.prior_concat(torch.cat((h[src], permission_state), dim=-1))
                # No evidence means runtime fallback, as in the full method.
                conditioned_src = torch.where((current_permissions.norm(dim=-1)>0)[:,None],conditioned_src,h[src])
                residual = conditioned_src - h[src]
                gate = torch.ones_like(permission_state)
            else:
                gate = torch.sigmoid(self.prior_gate(torch.cat((h[src], permission_state), dim=-1)))
                residual = gate * permission_state
            if self.permission_residual_cap_ratio:
                limit = self.permission_residual_cap_ratio * h[src].detach().norm(dim=-1, keepdim=True)
                residual = residual * (limit / residual.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)
            conditioned_src = h[src] + residual
            self.last_conditioning = {'nonzero': (current_permissions.norm(dim=-1) > 0).detach(),
                                      'permission_norm': permission_state.norm(dim=-1).detach(),
                                      'gate': gate.mean(dim=-1).detach(),
                                      'residual_norm': residual.norm(dim=-1).detach()}
            self.last_runtime_losses = (self.decoder(h[src], h[dst], F.one_hot(targets, len(RELATIONS)), inference=True).detach()
                                        if (self.prior_source_owned_scores or self.causal_target_prediction) and not self.training else None)
            relation_loss = self.decoder(conditioned_src, h[dst], F.one_hot(targets, len(RELATIONS)), inference=not self.training)
            return self.add_behavior_loss(relation_loss, conditioned_src, h[dst], target_attributes, targets)
        self.last_conditioning = None
        relation_loss = self.decoder(h[src], h[dst], F.one_hot(targets, len(RELATIONS)), inference=not self.training)
        self.last_runtime_losses = relation_loss.detach() if self.causal_target_prediction and not self.training else None
        return self.add_behavior_loss(relation_loss, h[src], h[dst], target_attributes, targets)


def feature(attrs, wv, command_context=False):
    values = [wv[word] for word in tokens(json.loads(attrs), command_context) if word in wv]
    return np.mean(values, axis=0) if values else np.zeros(wv.vector_size, dtype=np.float32)


def behavior_target(attrs, wv, command_context=False):
    """Current destination content, excluding its already predictable entity type."""
    words = tokens(json.loads(attrs), command_context)[1:]
    values = [wv[word] for word in words if word in wv]
    return np.mean(values, axis=0) if values else np.zeros(wv.vector_size, dtype=np.float32)


def observed_attributes(previous, incoming):
    """Missing fields are not evidence of deletion; a new executable resets details."""
    if not previous or incoming[0] != 'actor':
        return incoming
    if incoming == ['actor', 'parent']:
        return previous
    if len(previous) == len(incoming) == 4 and previous[1] == incoming[1]:
        # An exec of a different binary can keep proc.name: never inherit its args.
        if incoming[2] and previous[2] and incoming[2] != previous[2]:
            return incoming
        return [new or old for old, new in zip(previous, incoming)]
    return incoming


def initialize_encountered_attributes(attrs, lookup, batch, seen, wv, command_context=False):
    """Expose each new endpoint's observed identity before its first edge is scored."""
    for row in batch:
        for node, raw in ((row[1], row[4]), (row[2], row[5])):
            if node not in seen:
                attrs[lookup[node]] = torch.from_numpy(feature(raw, wv, command_context))
                seen.add(node)


def causal_batches(cursor, limit):
    """Flush only when a later event reuses an uncommitted EXECUTE actor."""
    batch = []
    executed = set()
    execute = RELATIONS.index('EXECUTE')
    for row in cursor:
        if batch and (row[1] in executed or row[2] in executed):
            yield batch
            batch = []
            executed.clear()
        batch.append(row)
        if row[3] == execute:
            executed.add(row[1])
        if len(batch) >= limit:
            yield batch
            batch = []
            executed.clear()
    if batch:
        yield batch


def matched_causal_batches(cursor, limit, excluded=frozenset()):
    """Expose completed EXECUTEs between microbatches; retain fixed-size optimizer groups."""
    stream = iter(cursor)
    while group := list(islice(stream, limit)):
        active = [row for row in group if row[0] not in excluded]
        if not active:
            continue
        pieces = list(causal_batches(active, limit))
        for index, piece in enumerate(pieces):
            yield piece, len(active), index == len(pieces) - 1


class CausalPermissionLineage:
    """Carry observed A context to later actor edges, never across snapshots."""

    def __init__(self, ttl_ns=1_000_000_000):
        self.ttl_ns = ttl_ns
        self.actors = {}

    def observe(self, ts, src, dst, relation, snapshot, anchor):
        if anchor is not None:
            current = (snapshot, ts, *anchor)
            self.actors[src] = current
        else:
            current = self.actors.get(src)
            if current is not None and (current[0] != snapshot or not 0 <= ts - current[1] <= self.ttl_ns):
                self.actors.pop(src, None)
                current = None
        if relation == RELATIONS.index('CLONE') and ':actor:' in dst and current is not None:
            self.actors[dst] = current
        return current[2:] if current is not None else None


def pass_split(model, dataset, split, wv, permission_dim, batch_size, neighbors, optimizer=None,
               node_score_reducer='max', excluded=frozenset(), permission_min_confidence=0.,
               confidence_aware_permission=False, top_card_permission=False, edge_min_local_evidence=0.,
               return_conditioning=False, return_support=False, command_context=False,
               matched_causal_history=False, permission_lineage_context=False,
               permission_prior_source_context=False, permission_prior_clone_lineage=False,
               same_batch_permission_context=False, admitted_edges=None, current_endpoint_features=False,
               causal_clone_score=False, edge_records=None, edge_callback=None, max_runs=None):
    """Bounded autograd batches, previous-batch-only graph, all nodes scored.

    SQLite is the disk-backed event/permission cache; graph state is O(nodes*K),
    not O(total events) and carries no cross-batch autograd history.
    """
    if node_score_reducer not in {'max', 'mean', 'top3'}: raise ValueError('unknown node score reducer')
    if causal_clone_score and node_score_reducer != 'max': raise ValueError('causal clone score requires max reducer')
    if same_batch_permission_context and not permission_prior_source_context:
        raise ValueError('same-batch permission requires causal prior-source context')
    if edge_callback is not None and (optimizer is not None or not model.capture_source or not model.prior_source_permission or not permission_prior_source_context):
        raise ValueError('edge callback requires frozen prior-source B with source capture and causal context')
    db = connect(dataset); total_loss = 0.; total_events = 0; scores = {}; support_relations = {}
    overlay_marker=Path(dataset)/'permission_overlay.json'
    sparse_overlay=overlay_marker.is_file() and json.loads(overlay_marker.read_text()).get('storage')=='sparse_zero'
    # Sparse view covers every source edge; INNER JOIN lets SQLite push down IDs
    # instead of materializing millions of zero rows for each history batch.
    history_join='JOIN' if sparse_overlay else 'LEFT JOIN'
    actor_contract=Path(dataset)/'dataset_contract.json'
    actor_policy=(json.loads(actor_contract.read_text()) if actor_contract.is_file() else {}).get('association_actor_policy','mapped_source_v1')
    if actor_policy not in ACTOR_POLICIES: db.close(); raise ValueError('unknown annotation actor policy')
    if actor_policy=='observed_process_v1' and model.aware and (not model.prior_source_permission or not permission_prior_source_context or
            same_batch_permission_context or permission_prior_clone_lineage or permission_lineage_context):
        db.close(); raise ValueError('observed-process policy requires isolated prior-source context, without lineage/same-batch variants')
    conditioning = defaultdict(list); conditioning_batches = 0; conditioning_active_batches = 0
    model.train(optimizer is not None)
    try:
        runs = db.execute('SELECT run FROM runs WHERE split=? ORDER BY run', (split,)).fetchall()
        for run, in runs[:max_runs] if max_runs is not None else runs:
            ids = [r[0] for r in db.execute('SELECT src FROM edges WHERE run=? UNION SELECT dst FROM edges WHERE run=?', (run, run))]
            lookup = {node: i for i, node in enumerate(ids)}
            loader = LastNeighborLoader(len(ids), neighbors)
            attrs = torch.zeros(len(ids), wv.vector_size)
            observed = {}
            initialized = set()
            # The upstream loader produces local encounter IDs; map those to
            # immutable disk IDs, without retaining event tensors in memory.
            encounter_ids = []
            # Cache only the most recent, same-snapshot source context.  It is
            # read before the current edge is scored and updated afterwards.
            prior_source_context = {}
            capture_candidates=bool(getattr(model,'capture_permission_candidates',False))
            candidate_encoder=FrozenAssociation(Path(json.loads(actor_contract.read_text())['association_model'])) if capture_candidates else None
            candidate_catalog={}
            prior_card_context = {} if edge_callback is not None else None
            lineage = CausalPermissionLineage() if permission_lineage_context and model.permission is not None else None
            lineage_by_edge = {}
            cursor = db.execute('''SELECT e.id,e.src,e.dst,e.relation,e.src_attrs,e.dst_attrs,e.context,e.ts,e.dynamic
                FROM edges e WHERE e.run=? ORDER BY e.ts,e.line''', (run,))
            batches = (matched_causal_batches(cursor, batch_size, excluded) if matched_causal_history
                       else ((batch, None, True) for batch in
                             (causal_batches(cursor, batch_size) if command_context
                              else iter(lambda: cursor.fetchmany(batch_size), []))))
            accumulating = False
            for raw_batch, group_size, update_now in batches:
                batch = [edge for edge in raw_batch if edge[0] not in excluded]
                if not batch:
                    continue
                if current_endpoint_features:
                    initialize_encountered_attributes(attrs, lookup, batch, initialized, wv, command_context)
                src = torch.tensor([lookup[e[1]] for e in batch]); dst = torch.tensor([lookup[e[2]] for e in batch])
                targets = torch.tensor([e[3] for e in batch])
                # Do not expose the current event's command, pathname or endpoint
                # while predicting its relation. These attributes become state only
                # after the edge has been scored, just like the relation itself.
                n_id, edge_index, eids = loader(torch.cat((src, dst)).unique())
                local = torch.full((len(ids),), -1, dtype=torch.long); local[n_id] = torch.arange(len(n_id))
                wanted = {encounter_ids[int(i)] for i in eids}
                if model.edge_conditioned_permission or model.prior_source_permission or lineage is not None:
                    wanted.update(edge[0] for edge in batch)
                wanted = sorted(wanted)
                history = {}
                for offset in range(0, len(wanted), 500):
                    subset = wanted[offset:offset + 500]
                    sql = 'SELECT e.id,e.relation,a.vector,a.probabilities,a.weights,a.top_vector,a.top_probability,e.src FROM edges e ' + history_join + ' association a ON a.edge=e.id WHERE e.id IN (' + ','.join('?' for _ in subset) + ')'
                    history.update({i: (r, b'\0' * len(v) if admitted_edges is not None and i not in admitted_edges and v is not None else v,
                                        q, w, top, top_q, owner)
                                    for i, r, v, q, w, top, top_q, owner in db.execute(sql, subset)})
                rel = torch.tensor([history[encounter_ids[int(i)]][0] for i in eids], dtype=torch.long)
                history_sources = (torch.tensor([int(local[lookup[history[encounter_ids[int(i)]][6]]]) for i in eids], dtype=torch.long)
                                   if model.permission_source_only else None)
                perm = np.zeros((len(eids), permission_dim), dtype=np.float32)
                current_perm = np.zeros((len(batch), permission_dim), dtype=np.float32)
                if capture_candidates:model.permission_candidates=[None]*len(batch)
                prior_cards = np.zeros((len(batch), permission_dim), dtype=np.float32) if edge_callback is not None else None
                prior_q = np.zeros(len(batch), dtype=np.float32) if edge_callback is not None else None
                confidence = np.zeros(len(eids), dtype=np.float32)
                if model.permission is not None or model.history_edge_projection is not None or model.history_attention_bias is not None or model.history_message_film is not None:
                    for j, i in enumerate(eids):
                        edge_id = encounter_ids[int(i)]
                        value, probabilities, weights, top_vector, top_probability = history[edge_id][1:6]
                        if value is None: raise ValueError('missing frozen A annotation; refusing runtime-only fallback')
                        global_confidence = (float(np.frombuffer(probabilities, dtype='<f2').max())
                                             if probabilities else 0.)
                        if edge_id in lineage_by_edge:
                            value, global_confidence = lineage_by_edge[edge_id]
                        if global_confidence >= permission_min_confidence:
                            if top_card_permission:
                                if top_vector is None: raise ValueError('top-card cache is incomplete; run annotate-node-detection')
                                if top_probability:
                                    perm[j] = np.frombuffer(top_vector, dtype='<f2')
                                    confidence[j] = min(1., float(top_probability))
                            elif confidence_aware_permission:
                                local_confidence = min(1., float(np.frombuffer(weights, dtype='<f2').sum())) if weights else 0.
                                if local_confidence:
                                    perm[j] = np.frombuffer(value, dtype='<f2') / local_confidence
                                    confidence[j] = local_confidence
                            else:
                                perm[j] = np.frombuffer(value, dtype='<f2')
                if model.prior_source_permission:
                    local_prior = {}
                    for j, row in enumerate(batch):
                        # Experimental replay: earlier rows may condition later
                        # rows, but the current row never sees its own A output.
                        previous = (local_prior.get(row[1], prior_source_context.get(row[1]))
                                    if same_batch_permission_context else prior_source_context.get(row[1]))
                        if permission_prior_source_context:
                            if previous is not None and previous[0] == row[6] and 0 <= row[7] - previous[1] <= 1_000_000_000:
                                current_perm[j] = previous[2]
                                if capture_candidates:
                                    context=row[6]
                                    if context not in candidate_catalog:
                                        cards=json.loads(db.execute('SELECT cards FROM contexts WHERE id=?',(context,)).fetchone()[0])
                                        candidate_catalog[context]=candidate_encoder.encode_context(cards)[0].numpy()
                                    z=candidate_catalog[context];weights=previous[3]
                                    if len(z)!=len(weights):raise ValueError('candidate IDs/order differ from frozen weights')
                                    model.permission_candidates[j]=(z,weights)
                            if prior_card_context is not None:
                                card = prior_card_context.get(row[1])
                                if card is not None and card[0] == row[6] and 0 <= row[7] - card[1] <= 1_000_000_000:
                                    prior_cards[j], prior_q[j] = card[2], card[3]
                            if same_batch_permission_context:
                                value = history[row[0]][1]
                                if value is None: raise ValueError('missing frozen A annotation')
                                if any(value):
                                    local_prior[row[1]] = (row[6], row[7], np.frombuffer(value, dtype='<f2').copy())
                                if permission_prior_clone_lineage and row[3] == RELATIONS.index('CLONE') and ':actor:' in row[2]:
                                    parent = local_prior.get(row[1], prior_source_context.get(row[1]))
                                    if parent is not None and parent[0] == row[6] and 0 <= row[7] - parent[1] <= 1_000_000_000:
                                        local_prior[row[2]] = parent
                        else:
                            if previous is not None and previous[0] == row[6]:
                                current_perm[j] = previous[1]
                            value, probabilities = history[row[0]][1:3]
                            if value is None:
                                raise ValueError('missing frozen A annotation for prior-source cache')
                            prior_confidence = (float(np.frombuffer(probabilities, dtype='<f2').max())
                                                if probabilities else 0.)
                            prior_source_context[row[1]] = (row[6],
                                np.frombuffer(value, dtype='<f2').copy()
                                if prior_confidence >= permission_min_confidence else np.zeros(permission_dim, dtype=np.float32))
                if model.edge_conditioned_permission:
                    for j, row in enumerate(batch):
                        value, probabilities, weights = history[row[0]][1:4]
                        if value is None: raise ValueError('missing frozen A annotation for current edge')
                        # Admit only frozen-A evidence that is both relevant to
                        # the prefix and locally supported by this current edge.
                        edge_confidence = (float(np.frombuffer(probabilities, dtype='<f2').max())
                                           if probabilities else 0.)
                        local_evidence = (float(np.frombuffer(weights, dtype='<f2').max())
                                          if weights else 0.)
                        if edge_confidence >= permission_min_confidence and local_evidence >= edge_min_local_evidence:
                            current_perm[j] = np.frombuffer(value, dtype='<f2')
                if model.shuffle_prior_permission:
                    active = np.flatnonzero(np.linalg.norm(current_perm, axis=1) > 0)
                    if len(active) > 1:
                        current_perm[active] = current_perm[active[np.roll(np.arange(len(active)), len(active) // 2)]].copy()
                # Current target attributes are labels only; state updates after scoring.
                target_attrs = (torch.from_numpy(np.stack([behavior_target(row[5], wv, command_context) for row in batch]))
                                if model.behavior_head is not None else None)
                with torch.set_grad_enabled(optimizer is not None):
                    losses = model(attrs[n_id], edge_index, rel, torch.from_numpy(perm), torch.from_numpy(confidence), torch.from_numpy(current_perm), local[src], local[dst], targets, history_sources, target_attrs)
                    if optimizer is not None:
                        if not accumulating:
                            optimizer.zero_grad()
                        (losses.sum() / (group_size or len(batch))).backward()
                        if update_now:
                            nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                            accumulating = False
                        else:
                            accumulating = True
                if return_conditioning and model.last_conditioning is not None:
                    conditioning_batches += 1
                    conditioning_active_batches += int(model.last_conditioning['nonzero'].any())
                    for key, value in model.last_conditioning.items(): conditioning[key].extend(value.cpu().numpy().tolist())
                values = losses.detach().numpy()
                dst_values = (model.last_runtime_losses.cpu().numpy()
                              if optimizer is None and model.last_runtime_losses is not None else values)
                total_loss += float(values.sum()); total_events += len(values)
                if optimizer is None:
                    for index, (row, loss, dst_loss) in enumerate(zip(batch, values, dst_values)):
                        if edge_callback is not None:
                            edge_callback(row, float(loss), float(dst_loss),
                                          model.last_runtime_source[index].cpu().numpy(),
                                          prior_cards[index], float(prior_q[index]))
                        if edge_records is not None:
                            edge_records.append((row[0], float(loss), float(dst_loss)))
                        for node, node_loss in ((row[1], loss), (row[2], dst_loss)):
                            total, count, first, second, third = scores.get(node, (0., 0, 0., 0., 0.))
                            if node_loss >= first:
                                first, second, third = float(node_loss), first, second
                                support_relations[node] = RELATIONS[row[3]]
                            elif node_loss >= second: second, third = float(node_loss), second
                            elif node_loss > third: third = float(node_loss)
                            scores[node] = (total + float(node_loss), count + 1, first, second, third)
                        if causal_clone_score and row[3] == RELATIONS.index('CLONE') and ':actor:' in row[2]:
                            parent_score = scores[row[1]][2]
                            total, count, first, second, third = scores[row[2]]
                            if parent_score > first:
                                scores[row[2]] = (total, count, parent_score, second, third)
                                support_relations[row[2]] = 'CLONE'
                if lineage is not None:
                    for row in batch:
                        value, probabilities = history[row[0]][1:3]
                        if value is None: raise ValueError('missing frozen A annotation for lineage context')
                        q = float(np.frombuffer(probabilities, dtype='<f2').max()) if probabilities else 0.
                        anchor = (value, q) if q >= permission_min_confidence and any(value) else None
                        effective = lineage.observe(row[7], row[1], row[2], row[3], row[6], anchor)
                        if effective is not None and anchor is None:
                            lineage_by_edge[row[0]] = effective
                if model.prior_source_permission and permission_prior_source_context:
                    for row in batch:
                        owner=permission_event_actor(row[1],row[2],RELATIONS[row[3]],actor_policy)
                        value, probabilities = history[row[0]][1:3]
                        if value is None: raise ValueError('missing frozen A annotation for prior-source context')
                        q = float(np.frombuffer(probabilities, dtype='<f2').max()) if probabilities else 0.
                        if q >= permission_min_confidence and any(value):
                            prior_source_context[owner] = (row[6], row[7], np.frombuffer(value, dtype='<f2').copy())
                            if capture_candidates:
                                weight_blob=history[row[0]][3]
                                weights=np.frombuffer(weight_blob,dtype='<f2').astype(np.float32) if weight_blob else np.empty(0,dtype=np.float32)
                                prior_source_context[owner]+= (weights,)
                            if prior_card_context is not None:
                                top = history[row[0]][4]
                                top_q = float(history[row[0]][5] or 0.)
                                if top is not None and top_q > 0:
                                    prior_card_context[owner] = (row[6], row[7], np.frombuffer(top, dtype='<f2').copy(), top_q)
                        if permission_prior_clone_lineage and row[3] == RELATIONS.index('CLONE') and ':actor:' in row[2]:
                            parent = prior_source_context.get(row[1])
                            if parent is not None and parent[0] == row[6] and 0 <= row[7] - parent[1] <= 1_000_000_000:
                                prior_source_context[row[2]] = parent
                # Only now reveal the just-scored edge and its endpoint attributes
                # to future predictions.
                for _, left, right, _, la, ra, *_ in batch:
                    for node, raw_attrs in ((left, la), (right, ra)):
                        if model.preserve_observed_attributes:
                            observed[node] = observed_attributes(observed.get(node), json.loads(raw_attrs))
                            raw_attrs = json.dumps(observed[node])
                        attrs[lookup[node]] = torch.from_numpy(feature(raw_attrs, wv, command_context))
                loader.insert(src, dst); encounter_ids.extend(e[0] for e in batch)
    finally: db.close()
    if total_events == 0: raise ValueError(f'empty split: {split}')
    if optimizer is None:
        scores = {node: (first if node_score_reducer == 'max' else total / count if node_score_reducer == 'mean'
                         else (first + second + third) / min(count, 3))
                  for node, (total, count, first, second, third) in scores.items()}
    summary = {'batches': conditioning_batches, 'nonzero_context_batches': conditioning_active_batches,
               'nonzero_context_batch_fraction': conditioning_active_batches / max(1, conditioning_batches),
               'nonzero_context_edge_fraction': float(np.mean(conditioning['nonzero'])) if conditioning['nonzero'] else 0.,
               'permission_state_norm': distribution(conditioning['permission_norm']),
               'gate': distribution(conditioning['gate']), 'adapter_logits_norm': distribution(conditioning['adapter_norm'])}
    result = (total_loss / total_events, scores)
    if return_conditioning: result += (summary,)
    if return_support: result += (support_relations,)
    return result


def node_type(node):
    for kind in ('actor', 'resource', 'net_target'):
        if ':' + kind + ':' in node: return kind
    return 'other'


def prediction(score, node, threshold):
    return score > (threshold[node_type(node)] if isinstance(threshold, dict) else threshold)


def metrics(labels, scores, threshold, nodes=None, predictions=None):
    from sklearn.metrics import (average_precision_score, confusion_matrix,
                                 matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)
    predictions = (np.asarray([prediction(score, node, threshold) for score, node in zip(scores, nodes)])
                   if predictions is None and nodes is not None else np.asarray(scores) > threshold
                   if predictions is None else np.asarray(predictions))
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    p, r, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary', zero_division=0)
    return {'nodes': len(labels), 'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
            'precision': p, 'recall': r, 'f1': f1, 'mcc': float(matthews_corrcoef(labels, predictions)),
            'auprc': float(average_precision_score(labels, scores)),
            'auroc': float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
            'fpr': float(fp / (fp + tn)) if fp + tn else None, 'threshold': threshold}


def validation_threshold(scores, quantile):
    """Deterministic benign-only operating point; labels never enter calibration."""
    if not scores:
        raise ValueError('empty validation scores')
    return float(np.quantile(np.fromiter(scores.values(), dtype=np.float64), quantile, method='higher'))


def type_conditioned_threshold(scores, quantile):
    """Type-specific benign calibration for heterogeneous provenance entities."""
    grouped = defaultdict(list)
    for node, score in scores.items(): grouped[node_type(node)].append(score)
    return {kind: float(np.quantile(values, quantile, method='higher'))
            for kind, values in grouped.items() if values}


def outlier_cluster(scores, nodes, threshold, seed):
    """ORTHRUS-style post-threshold filtering; never receives GT labels."""
    initial = np.asarray([prediction(score, node, threshold) for score, node in zip(scores, nodes)])
    selected = np.flatnonzero(initial)
    if len(selected) < 2 or np.allclose(np.asarray(scores)[selected], scores[selected[0]]):
        return initial, {'applied': False, 'candidates': int(len(selected))}
    from sklearn.cluster import KMeans
    values = np.asarray(scores, dtype=np.float64)[selected].reshape(-1, 1)
    labels = KMeans(n_clusters=2, random_state=seed, n_init=10).fit_predict(values)
    centers = [float(values[labels == index].mean()) for index in range(2)]
    output = np.zeros(len(nodes), dtype=np.int64)
    output[selected[labels == int(np.argmax(centers))]] = 1
    return output, {'applied': True, 'candidates': int(len(selected)), 'retained': int(output.sum()),
                    'centers': centers}


def evaluation_truth(dataset, path=None):
    """Load immutable dataset labels or a separately versioned evaluation subset."""
    if path is None:
        db = connect(dataset)
        try: return {node: label for node, label in db.execute('SELECT node,label FROM truth')}, None
        finally: db.close()
    path = Path(path)
    truth = {}
    for row in rows(path):
        node, label = row.get('node_id'), row.get('label')
        if not node or label not in (0, 1) or node in truth:
            raise ValueError(f'invalid or duplicate external evaluation label: {node}')
        truth[node] = int(label)
    if not truth: raise ValueError('external evaluation truth is empty')
    return truth, {'path': str(path.resolve()), 'sha256': digest(path), 'labels': len(truth)}


def native_error_report(baseline_path, treatment_path, output):
    """Post-hoc test report only; it never feeds training or thresholds."""
    baseline_path, treatment_path, output = Path(baseline_path), Path(treatment_path), Path(output)
    if output.exists(): raise ValueError(f'refusing to overwrite: {output}')
    def load(path):
        value = {row['node_id']: row for row in rows(path)}
        if len(value) != sum(1 for _ in rows(path)): raise ValueError(f'duplicate node in {path}')
        return value
    baseline, treatment = load(baseline_path), load(treatment_path)
    if baseline.keys() != treatment.keys(): raise ValueError('baseline/treatment node universes differ')
    totals, by_type, by_relation = Counter(), defaultdict(Counter), defaultdict(Counter)
    for node in baseline:
        left, right = baseline[node], treatment[node]
        if left.get('label') != right.get('label'): raise ValueError(f'label mismatch for {node}')
        label, old, new = left.get('label'), int(left['prediction']), int(right['prediction'])
        if label is None or old == new: continue
        outcome = ('added_tp' if label and new else 'lost_tp' if label else 'added_fp' if new else 'removed_fp')
        owner = right if new else left
        totals[outcome] += 1
        by_type[node_type(node)][outcome] += 1
        by_relation[str(owner.get('max_loss_relation') or 'unknown')][outcome] += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    dump(output, {'scope': 'post-hoc final-test error accounting only; not used for training, epoch selection, or thresholds',
                  'baseline_nodes': str(baseline_path.resolve()), 'treatment_nodes': str(treatment_path.resolve()),
                  'outcomes': dict(totals), 'by_node_type': {key: dict(value) for key, value in by_type.items()},
                  'by_max_loss_incident_relation': {key: dict(value) for key, value in by_relation.items()}})


def completed_history(output, name, epochs):
    """Return a fully trained history only when its checkpoint is present."""
    checkpoint = Path(output) / (name + '.pt')
    history = Path(output) / (name + '_history.json')
    if not checkpoint.exists() or not history.exists(): return None
    try: value = json.loads(history.read_text())
    except json.JSONDecodeError: return None
    return value if len(value) == epochs else None


def run_arguments(args):
    """Stable contract fields; --resume changes execution, not the experiment."""
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items() if key != 'resume'}


def freeze_runtime_backbone(model, checkpoint):
    """Keep the runtime detector fixed; train only the permission adapter."""
    loaded = model.load_state_dict(torch.load(checkpoint, weights_only=True), strict=False)
    prefixes = (('edge_',) if model.edge_conditioned_permission else
                ('prior_permission.', 'prior_gate.') if model.prior_source_permission else
                ('permission.', 'gate.'))
    if loaded.unexpected_keys or any(not key.startswith(prefixes) for key in loaded.missing_keys):
        raise ValueError('runtime checkpoint is incompatible with the permission adapter')
    for module in (model.src_linear, model.dst_linear, model.encoder, model.decoder):
        for parameter in module.parameters():
            parameter.requires_grad_(False)


def train(args):
    from gensim.models import Word2Vec
    frozen_runtime = args.frozen_runtime_dir
    if frozen_runtime:
        for name in ('runtime_only.pt', 'attributes.word2vec'):
            if not (frozen_runtime / name).is_file():
                raise ValueError(f'missing frozen runtime artifact: {frozen_runtime / name}')
    contract = validate(args.dataset, args.association_model)
    if args.actor_policy != contract.get('association_actor_policy','mapped_source_v1'):
        raise ValueError('training actor policy must match the association cache')
    if args.permission_lineage_context and not contract.get('association_observability_gate'):
        raise ValueError('lineage context requires observable-only frozen A anchors')
    if args.permission_prior_source_context and not contract.get('association_observability_gate') and not args.allow_unobserved_prior_context:
        raise ValueError('ungated prior-source context requires --allow-unobserved-prior-context')
    if (args.permission_edge_conditioned or args.permission_history_edge_features or args.permission_history_edge_attention or args.permission_history_edge_film or args.permission_prior_source) and 'max(0,q_ki-q_ki_previous)' in contract.get('association_cache', ''):
        raise ValueError('permission-conditioned experiment requires a fresh non-incremental q*a cache')
    if args.permission_edge_conditioned and any((args.permission_source_only, args.endpoint_specific_permission,
                                                 args.confidence_aware_permission, args.top_card_permission,
                                                 args.incremental_evidence)):
        raise ValueError('edge-conditioned experiment is isolated from node-injection variants')
    if args.permission_history_edge_features and any((args.permission_edge_conditioned, args.permission_source_only,
                                                       args.endpoint_specific_permission, args.confidence_aware_permission,
                                                       args.top_card_permission, args.incremental_evidence)):
        raise ValueError('history-edge conditioning is isolated from decoder and node-injection variants')
    if args.permission_history_edge_attention and any((args.permission_edge_conditioned, args.permission_history_edge_features,
                                                        args.permission_source_only, args.endpoint_specific_permission,
                                                        args.confidence_aware_permission, args.top_card_permission,
                                                        args.incremental_evidence)):
        raise ValueError('history-edge attention is isolated from feature, decoder, and node-injection variants')
    if args.permission_history_edge_film and any((args.permission_edge_conditioned, args.permission_history_edge_features,
                                                   args.permission_history_edge_attention, args.permission_source_only,
                                                   args.endpoint_specific_permission, args.confidence_aware_permission,
                                                   args.top_card_permission, args.incremental_evidence, args.permission_prior_source)):
        raise ValueError('history-edge FiLM is isolated from feature, attention, decoder, and node-injection variants')
    if args.permission_prior_source and any((args.permission_edge_conditioned, args.permission_history_edge_features,
                                             args.permission_history_edge_attention, args.permission_history_edge_film,
                                             args.permission_source_only, args.endpoint_specific_permission,
                                             args.confidence_aware_permission, args.top_card_permission,
                                             args.incremental_evidence)):
        raise ValueError('prior-source conditioning is isolated from all other permission injection variants')
    excluded, filter_info = load_thread_filter(args.thread_filter, args.dataset)
    admitted_edges, admission_info = load_permission_admission(args.permission_admission, args.dataset)
    weights = relation_balance(args.dataset) if args.balanced_relations else None
    truth, truth_info = evaluation_truth(args.dataset, args.evaluation_truth)
    diagnostic_only = bool(contract.get('tuning_subset')) or not contract['gt_quality'].startswith('evidence_qualified')
    if contract['smoke_events_per_round'] and not args.allow_smoke: raise ValueError('truncated smoke data cannot be used for a full experiment')
    if not contract['gt_quality'].startswith('evidence_qualified') and not args.allow_stage_gt:
        raise ValueError('GT is not evidence-qualified actor-node GT; use --allow-stage-gt ONLY for an explicitly labelled diagnostic run')
    if args.output.exists() and not args.resume: raise ValueError(f'refusing to overwrite: {args.output}')
    db = connect(args.dataset)
    if db.execute('SELECT count(*) FROM association').fetchone()[0] != db.execute('SELECT count(*) FROM edges').fetchone()[0]:
        db.close(); raise ValueError('run annotate-node-detection first; incomplete frozen A cache')
    db.close()
    contract_path = args.output / 'experiment_contract.json'
    if args.resume:
        if not contract_path.exists(): raise ValueError('cannot resume without an experiment contract')
        if json.loads(contract_path.read_text()).get('arguments') != run_arguments(args):
            raise ValueError('resume arguments differ from the frozen experiment contract')
    else:
        args.output.mkdir(parents=True)
        dump(contract_path, {**contract, 'arguments': run_arguments(args), 'thread_filter': filter_info,
             'permission_admission': admission_info,
             'evaluation_truth': truth_info,
             'frozen_runtime': ({name: digest(frozen_runtime / name) for name in ('runtime_only.pt', 'attributes.word2vec')}
                                if frozen_runtime else None),
             'backbone': 'vendored ORTHRUS GraphTransformer + EdgeTypeDecoder; project-specific Sysdig/feature adapter',
             'loss': ('edge relation cross entropy + source-history-conditioned target cosine surprise' if args.causal_target_prediction else
                      'edge relation cross entropy + current target attribute cosine surprise' if args.behavior_target_prediction else
                      'edge relation cross entropy only'),
             'node_score': (f'{args.node_score_reducer} actor-owned relation plus target surprise; destination relation only'
                            if args.causal_target_prediction else f'{args.node_score_reducer} incident edge loss'),
             'node_features': ('first-observed endpoint identity before first edge; later attributes remain causal'
                               if args.current_endpoint_features else 'previously observed endpoint attributes only'),
             'threshold': f'benign validation {"per-node-type " if args.threshold_by_node_type else ""}score quantile q={args.threshold_quantile}; no test-tuned calibration',
             'permission_training': ('frozen A and runtime backbone; benign-only source permission projection/gate'
                                     if args.edge_freeze_runtime_backbone and not args.permission_edge_conditioned
                                     else 'frozen A; benign-only edge-conditioned decoder adapter' if args.permission_edge_conditioned
                                     else 'frozen A; benign-only historical-edge message FiLM' if args.permission_history_edge_film
                                     else 'frozen A; benign-only historical-edge attention-logit bias' if args.permission_history_edge_attention
                                     else 'frozen A; benign-only historical-edge feature projection Wp' if args.permission_history_edge_features
                                     else 'frozen A; observed same-actor and CLONE-child, same-snapshot, one-second prior context at the current decoder' if args.permission_prior_clone_lineage
                                     else 'frozen A; observed same-actor, same-snapshot, one-second prior context at the current decoder' if args.permission_prior_source_context
                                     else 'frozen A; strictly prior, same-snapshot source context at the current decoder' if args.permission_prior_source
                                     else 'frozen A; observed causal parent-child context on historical edges; benign-only gated residual' if args.permission_lineage_context
                                     else 'frozen A; jointly train B and Wp on benign train'),
             'source_hashes': {str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), ROOT/'src/causal_permission_prefix.py', ROOT/'baselines/orthrus/src/encoders.py', ROOT/'baselines/orthrus/src/decoders.py', ROOT/'baselines/orthrus/src/temporal.py']}})
    word2vec_path = args.output / 'attributes.word2vec'
    if frozen_runtime:
        progress(args.output, phase='word2vec_frozen', source=str(frozen_runtime / 'attributes.word2vec'))
        w2v = Word2Vec.load(str(frozen_runtime / 'attributes.word2vec'))
    elif args.resume and word2vec_path.exists():
        progress(args.output, phase='word2vec_reused', split='benign_train_only')
        w2v = Word2Vec.load(str(word2vec_path))
    else:
        progress(args.output, phase='word2vec', split='benign_train_only')
        w2v = Word2Vec(sentences=Sentences(args.dataset, excluded, args.causal_command_context), vector_size=args.hidden, window=5, min_count=1, workers=1, seed=args.seed, epochs=args.word_epochs)
        w2v.save(str(word2vec_path))
    permission_dim = FrozenAssociation(args.association_model).dim
    metrics_path = args.output / 'metrics.json'
    results = json.loads(metrics_path.read_text()) if args.resume and metrics_path.exists() else {}
    treatment = ('permission_edge_conditioned' if args.permission_edge_conditioned else
                 'permission_history_film' if args.permission_history_edge_film else
                 'permission_history_attention' if args.permission_history_edge_attention else
                 'permission_history_edge' if args.permission_history_edge_features else
                 'permission_causal_clone_source' if args.permission_prior_clone_lineage else
                 'permission_causal_prior_source' if args.permission_prior_source_context else
                 'permission_prior_source' if args.permission_prior_source else 'permission_aware')
    variants = (('runtime_only', False),) if args.runtime_only else ((treatment, True),) if args.permission_only else (('runtime_only', False), (treatment, True))
    for name, aware in variants:
        torch.manual_seed(args.seed)
        if name in results:
            progress(args.output, phase=name + '_reused', selected_epoch=results[name]['selected_epoch'])
            continue
        model = NodeDetector(args.hidden, permission_dim, args.hidden, args.heads, args.dropout, aware, args.permission_gate_bias, args.preserve_observed_attributes, args.permission_source_only, args.endpoint_specific_permission, weights, args.confidence_aware_permission, args.permission_edge_conditioned, args.edge_residual_penalty, args.edge_permission_source_owned_scores, args.permission_history_edge_features, args.permission_history_edge_attention, args.permission_history_edge_film, args.permission_prior_source, args.permission_residual_cap_ratio, args.behavior_target_prediction, args.shuffle_prior_permission, args.prior_source_owned_scores, args.causal_target_prediction, getattr(args,'prior_concat_fusion',False))
        if aware and args.edge_freeze_runtime_backbone:
            freeze_runtime_backbone(model, (frozen_runtime or args.output) / 'runtime_only.pt')
        history = completed_history(args.output, name, args.epochs) if args.resume else None
        if history:
            selected = min(history, key=lambda item: item['benign_val_ce'])['epoch']
            progress(args.output, phase=name + '_checkpoint_reused', selected_epoch=selected)
        else:
            optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
            best = float('inf'); history = []; selected = None
            for epoch in range(1, args.epochs + 1):
                loss, _ = pass_split(model, args.dataset, 'train', w2v.wv, permission_dim, args.batch_size, args.neighbors, optimizer, args.node_score_reducer, excluded=excluded, permission_min_confidence=args.permission_min_confidence, confidence_aware_permission=args.confidence_aware_permission, top_card_permission=args.top_card_permission, edge_min_local_evidence=args.edge_min_local_evidence, command_context=args.causal_command_context, matched_causal_history=args.matched_causal_history, permission_lineage_context=args.permission_lineage_context, permission_prior_source_context=args.permission_prior_source_context, permission_prior_clone_lineage=args.permission_prior_clone_lineage, same_batch_permission_context=args.same_batch_permission_context, admitted_edges=admitted_edges, current_endpoint_features=args.current_endpoint_features)
                val_loss, _ = pass_split(model, args.dataset, 'val', w2v.wv, permission_dim, args.batch_size, args.neighbors, node_score_reducer=args.node_score_reducer, excluded=excluded, permission_min_confidence=args.permission_min_confidence, confidence_aware_permission=args.confidence_aware_permission, top_card_permission=args.top_card_permission, edge_min_local_evidence=args.edge_min_local_evidence, command_context=args.causal_command_context, matched_causal_history=args.matched_causal_history, permission_lineage_context=args.permission_lineage_context, permission_prior_source_context=args.permission_prior_source_context, permission_prior_clone_lineage=args.permission_prior_clone_lineage, same_batch_permission_context=args.same_batch_permission_context, admitted_edges=admitted_edges, current_endpoint_features=args.current_endpoint_features)
                history.append({'epoch': epoch, 'train_ce': loss, 'benign_val_ce': val_loss})
                if val_loss < best:
                    best = val_loss; selected = epoch
                    torch.save(model.state_dict(), args.output / (name + '.pt'))
                dump(args.output / (name + '_history.json'), history)
                progress(args.output, phase=name, epoch=epoch, epochs=args.epochs, train_ce=loss, benign_val_ce=val_loss, selected_epoch=selected)
        model.load_state_dict(torch.load(args.output / (name + '.pt'), weights_only=True))
        progress(args.output, phase=name + '_calibrating', selected_epoch=selected)
        _, val_scores = pass_split(model, args.dataset, 'val', w2v.wv, permission_dim, args.batch_size, args.neighbors, node_score_reducer=args.node_score_reducer, excluded=excluded, permission_min_confidence=args.permission_min_confidence, confidence_aware_permission=args.confidence_aware_permission, top_card_permission=args.top_card_permission, edge_min_local_evidence=args.edge_min_local_evidence, command_context=args.causal_command_context, matched_causal_history=args.matched_causal_history, permission_lineage_context=args.permission_lineage_context, permission_prior_source_context=args.permission_prior_source_context, permission_prior_clone_lineage=args.permission_prior_clone_lineage, same_batch_permission_context=args.same_batch_permission_context, admitted_edges=admitted_edges, current_endpoint_features=args.current_endpoint_features)
        threshold = (type_conditioned_threshold(val_scores, args.threshold_quantile)
                     if args.threshold_by_node_type else validation_threshold(val_scores, args.threshold_quantile))
        progress(args.output, phase=name + '_testing', selected_epoch=selected, threshold=threshold)
        _, test_scores, support_relations = pass_split(model, args.dataset, 'test', w2v.wv, permission_dim, args.batch_size, args.neighbors, node_score_reducer=args.node_score_reducer, excluded=excluded, permission_min_confidence=args.permission_min_confidence, confidence_aware_permission=args.confidence_aware_permission, top_card_permission=args.top_card_permission, edge_min_local_evidence=args.edge_min_local_evidence, return_support=True, command_context=args.causal_command_context, matched_causal_history=args.matched_causal_history, permission_lineage_context=args.permission_lineage_context, permission_prior_source_context=args.permission_prior_source_context, permission_prior_clone_lineage=args.permission_prior_clone_lineage, same_batch_permission_context=args.same_batch_permission_context, admitted_edges=admitted_edges, current_endpoint_features=args.current_endpoint_features)
        nodes = sorted(n for n in test_scores if n in truth)
        if not nodes: raise ValueError('no exact GT-node matches; refusing to invent labels')
        all_nodes = sorted(test_scores)
        all_scores = [test_scores[n] for n in all_nodes]
        all_predicted = (outlier_cluster(all_scores, all_nodes, threshold, args.seed)
                     if args.outlier_clustering else
                     (np.asarray([prediction(score, node, threshold) for score, node in zip(all_scores, all_nodes)]),
                      {'applied': False, 'candidates': int(sum(prediction(score, node, threshold) for score, node in zip(all_scores, all_nodes))) }))
        all_predicted, cluster_info = all_predicted
        predictions = dict(zip(all_nodes, all_predicted.tolist()))
        scores = [test_scores[n] for n in nodes]
        predicted = [predictions[n] for n in nodes]
        with (args.output / (name + '_nodes.jsonl')).open('w') as out:
            for node, score in sorted(test_scores.items()):
                out.write(json.dumps({'node_id': node, 'score': score, 'label': truth.get(node), 'max_loss_relation': support_relations.get(node),
                                      'prediction': int(predictions.get(node, prediction(score, node, threshold)) )}) + '\n')
        result = metrics([truth[n] for n in nodes], scores, threshold, nodes, predicted)
        if args.permission_edge_conditioned and aware:
            _, _, train_conditioning = pass_split(model, args.dataset, 'train', w2v.wv, permission_dim, args.batch_size, args.neighbors, node_score_reducer=args.node_score_reducer, excluded=excluded, permission_min_confidence=args.permission_min_confidence, confidence_aware_permission=args.confidence_aware_permission, top_card_permission=args.top_card_permission, edge_min_local_evidence=args.edge_min_local_evidence, return_conditioning=True, command_context=args.causal_command_context, matched_causal_history=args.matched_causal_history)
            _, _, val_conditioning = pass_split(model, args.dataset, 'val', w2v.wv, permission_dim, args.batch_size, args.neighbors, node_score_reducer=args.node_score_reducer, excluded=excluded, permission_min_confidence=args.permission_min_confidence, confidence_aware_permission=args.confidence_aware_permission, top_card_permission=args.top_card_permission, edge_min_local_evidence=args.edge_min_local_evidence, return_conditioning=True, command_context=args.causal_command_context, matched_causal_history=args.matched_causal_history)
            result['conditioning_benign'] = {'train': train_conditioning, 'val': val_conditioning}
            dump(args.output / (name + '_conditioning_benign.json'), result['conditioning_benign'])
        result.update(selected_epoch=selected, unknown_gt_nodes=len(test_scores) - len(nodes),
                      gt_quality='strict_unknown_excluded' if truth_info else contract['gt_quality'],
                      outlier_clustering=cluster_info, diagnostic_only=diagnostic_only)
        results[name] = result; dump(metrics_path, results)
    if not (args.permission_only or args.runtime_only):
        dump(args.output / 'comparison.json', {
            'dataset': str(args.dataset), 'diagnostic_only': diagnostic_only,
            'baseline': 'runtime_only', 'treatment': treatment,
            'permission_minus_runtime': {key: results[treatment][key] - results['runtime_only'][key]
                                       for key in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'mcc', 'auprc', 'fpr')}})
    progress(args.output, phase='completed', diagnostic_only=diagnostic_only, metrics=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--behavior-target-prediction', action='store_true',
                        help='pilot: predict current destination attributes from prior runtime and permission context')
    parser.add_argument('--causal-target-prediction', action='store_true',
                        help='predict current target from prior source state and observed relation; score target surprise on actor only')
    parser.add_argument('--shuffle-prior-permission', action='store_true',
                        help='pilot control: permute active prior permission vectors within each causal batch')
    parser.add_argument('command', choices=['prepare', 'fork', 'migrate', 'annotate', 'diagnose-prefix', 'analyze-errors', 'train', 'status'])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--association-model', type=Path, default=ASSOCIATION)
    parser.add_argument('--actor-policy',choices=ACTOR_POLICIES,default='mapped_source_v1',
                        help='A prefix actor policy; must match checkpoint training metadata')
    parser.add_argument('--event-selector', type=Path, help='frozen weak-MIL event selector for annotation only')
    parser.add_argument('--process-level-permission', action='store_true',
                        help='annotate a bounded q-weighted card context without event attention')
    parser.add_argument('--node-ground-truth', type=Path, default=DEFAULT_GT)
    parser.add_argument('--evaluation-truth', type=Path, help='immutable external evaluation-only JSONL subset')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--baseline-nodes', type=Path)
    parser.add_argument('--treatment-nodes', type=Path)
    parser.add_argument('--smoke-events', type=int, default=0)
    parser.add_argument('--allow-smoke', action='store_true')
    parser.add_argument('--allow-stage-gt', action='store_true')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--word-epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--neighbors', type=int, default=20)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--threshold-quantile', type=float, default=0.99)
    parser.add_argument('--node-score-reducer', choices=('max', 'mean', 'top3'), default='max')
    parser.add_argument('--permission-gate-bias', type=float, default=-2.)
    parser.add_argument('--permission-residual-cap-ratio', type=float, default=0.,
                        help='cap prior-source permission residual relative to the runtime source embedding norm')
    parser.add_argument('--preserve-observed-attributes', action='store_true')
    parser.add_argument('--current-endpoint-features', action='store_true',
                        help='initialize a first-seen node from its observed endpoint identity before scoring its first edge')
    parser.add_argument('--causal-command-context', action='store_true', help='make completed EXECUTE commands visible to later actor events')
    parser.add_argument('--matched-causal-history', action='store_true', help='causal EXECUTE history with one optimizer update per original batch')
    parser.add_argument('--permission-source-only', action='store_true')
    parser.add_argument('--permission-lineage-context', action='store_true',
                        help='carry observed frozen-A source context across causal CLONE lineage for at most 1 second')
    parser.add_argument('--endpoint-specific-permission', action='store_true', help='learn separate permission projections for source and target endpoints')
    parser.add_argument('--permission-min-confidence', type=float, default=0.,
                        help='only inject an A vector when its maximum card association probability reaches this value')
    parser.add_argument('--confidence-aware-permission', action='store_true',
                        help='separate q*a confidence from permission direction and gate it at source processes')
    parser.add_argument('--top-card-permission', action='store_true',
                        help='use the card with maximum local q*a evidence instead of a mixed-card vector')
    parser.add_argument('--balanced-relations', action='store_true', help='benign relation balancing during training only')
    parser.add_argument('--thread-filter', type=Path, help='compact CLONE_THREAD edge-ID sidecar')
    parser.add_argument('--permission-admission', type=Path,
                        help='optional read-only edge-ID sidecar for a candidate-consistency pilot')
    parser.add_argument('--threshold-by-node-type', action='store_true')
    parser.add_argument('--outlier-clustering', action='store_true', help='ORTHRUS-style two-cluster filtering after benign validation threshold')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--force', action='store_true', help='rebuild association cache in this dataset version')
    parser.add_argument('--allow-unobserved-prior-context', action='store_true',
                        help='explicitly allow ungated frozen-A evidence for the prior-source experiment')
    parser.add_argument('--incremental-evidence', action='store_true', help='inject only positive same-actor prefix score increments')
    parser.add_argument('--require-resource-evidence', action='store_true',
                        help='abstain from permission injection when the causal Sysdig prefix has no observed resource')
    parser.add_argument('--association-command-view',choices=('stored_v1','recorded_command_v1'),default='stored_v1',
                        help='versioned A-only command feature view; different views require separate annotation caches')
    parser.add_argument('--require-owned-card', action='store_true',
                        help='use only cards whose workload Pod UID matches the Sysdig event; unknown owner abstains')
    parser.add_argument('--permission-edge-conditioned', action='store_true',
                        help='condition only the current edge decoder with its source actor permission context')
    parser.add_argument('--permission-history-edge-features', action='store_true',
                        help='append frozen A q*a permission semantics to historical GraphTransformer edge features')
    parser.add_argument('--permission-history-edge-attention', action='store_true',
                        help='use frozen A q*a permission semantics as historical GraphTransformer attention-logit bias')
    parser.add_argument('--permission-history-edge-film', action='store_true',
                        help='FiLM-modulate historical GraphTransformer messages with frozen A q*a semantics')
    parser.add_argument('--permission-prior-source', action='store_true',
                        help='condition only the current source decoder state with its strictly prior frozen-A context')
    parser.add_argument('--permission-prior-source-context', action='store_true',
                        help='carry nonzero frozen-A evidence from completed batches to the same actor for at most one second')
    parser.add_argument('--same-batch-permission-context', action='store_true',
                        help='also use strictly earlier same-actor evidence within the current batch')
    parser.add_argument('--permission-prior-clone-lineage', action='store_true',
                        help='also pass observed source context to a CLONE child after that edge is scored')
    parser.add_argument('--edge-residual-penalty', type=float, default=0.,
                        help='benign-training L2 penalty on the gated current-edge permission residual')
    parser.add_argument('--edge-permission-source-owned-scores', action='store_true',
                        help='apply a permission-conditioned edge score only to its source actor; destination uses runtime score')
    parser.add_argument('--prior-source-owned-scores', action='store_true',
                        help='score the source with prior permission; keep the destination runtime-only')
    parser.add_argument('--edge-freeze-runtime-backbone', '--freeze-runtime-backbone',
                        dest='edge_freeze_runtime_backbone', action='store_true',
                        help='initialize from runtime-only checkpoint and train only the permission adapter')
    parser.add_argument('--frozen-runtime-dir', type=Path,
                        help='reuse an existing runtime_only.pt and matching attributes.word2vec without retraining the baseline')
    parser.add_argument('--edge-min-local-evidence', type=float, default=0.,
                        help='require max current-event q*a evidence before conditioning an edge')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--permission-only', action='store_true',
                        help='run only the selected permission-conditioned treatment')
    parser.add_argument('--runtime-only', action='store_true',
                        help='run only the runtime-only control with the same graph layout')
    args = parser.parse_args()
    if min(args.epochs, args.word_epochs, args.batch_size, args.neighbors, args.hidden, args.heads, args.threads) < 1 or args.hidden % args.heads or args.smoke_events < 0 or not 0 < args.threshold_quantile < 1 or not 0 <= args.permission_min_confidence <= 1 or not 0 <= args.edge_min_local_evidence <= 1 or args.edge_residual_penalty < 0:
        parser.error('positive dimensions/counts required; hidden must be divisible by heads')
    if not 0 <= args.permission_residual_cap_ratio <= 1:
        parser.error('--permission-residual-cap-ratio must be between 0 and 1')
    if args.permission_only and args.runtime_only:
        parser.error('--permission-only and --runtime-only are mutually exclusive')
    if args.permission_admission and not (args.permission_only and args.permission_prior_source):
        parser.error('--permission-admission requires a prior-source permission-only experiment')
    if args.edge_permission_source_owned_scores and not args.permission_edge_conditioned:
        parser.error('--edge-permission-source-owned-scores requires --permission-edge-conditioned')
    if args.prior_source_owned_scores and not args.permission_prior_source:
        parser.error('--prior-source-owned-scores requires --permission-prior-source')
    if args.permission_lineage_context and (not args.permission_source_only or args.runtime_only):
        parser.error('--permission-lineage-context requires --permission-source-only and a permission-aware treatment')
    if args.permission_prior_source_context and not args.permission_prior_source:
        parser.error('--permission-prior-source-context requires --permission-prior-source')
    if args.same_batch_permission_context and not args.permission_prior_source_context:
        parser.error('--same-batch-permission-context requires --permission-prior-source-context')
    if args.permission_residual_cap_ratio and not args.permission_prior_source:
        parser.error('--permission-residual-cap-ratio requires --permission-prior-source')
    if args.behavior_target_prediction and args.causal_target_prediction:
        parser.error('choose only one behavior target objective')
    if (args.behavior_target_prediction or args.causal_target_prediction) and not args.permission_prior_source:
        parser.error('behavior target prediction requires --permission-prior-source for matched arms')
    if args.shuffle_prior_permission and not ((args.behavior_target_prediction or args.causal_target_prediction) and args.permission_prior_source and args.permission_only):
        parser.error('--shuffle-prior-permission requires a permission-only behavior-target run')
    if args.allow_unobserved_prior_context and not args.permission_prior_source_context:
        parser.error('--allow-unobserved-prior-context requires --permission-prior-source-context')
    if args.permission_prior_clone_lineage and not args.permission_prior_source_context:
        parser.error('--permission-prior-clone-lineage requires --permission-prior-source-context')
    if args.permission_lineage_context and any((args.permission_edge_conditioned, args.permission_history_edge_features,
                                                args.permission_history_edge_attention, args.permission_history_edge_film,
                                                args.permission_prior_source, args.confidence_aware_permission,
                                                args.top_card_permission, args.incremental_evidence)):
        parser.error('--permission-lineage-context is isolated to the source-only gated residual')
    if args.edge_freeze_runtime_backbone and not (args.permission_edge_conditioned or args.permission_source_only or args.permission_prior_source):
        parser.error('--freeze-runtime-backbone requires a source-owned permission variant')
    if args.frozen_runtime_dir and not (args.permission_only and args.edge_freeze_runtime_backbone):
        parser.error('--frozen-runtime-dir requires --permission-only and --edge-freeze-runtime-backbone')
    if (args.permission_history_edge_features or args.permission_history_edge_attention or args.permission_history_edge_film or args.permission_prior_source) and any((args.edge_residual_penalty, args.edge_permission_source_owned_scores,
                                                                                                                                                                args.edge_freeze_runtime_backbone and not args.permission_prior_source, args.edge_min_local_evidence)):
        parser.error('this permission conditioning variant does not use decoder-residual options')
    torch.set_num_threads(args.threads)
    if args.command == 'prepare': prepare(args.dataset, args.smoke_events, args.node_ground_truth)
    elif args.command == 'fork':
        if args.output is None: parser.error('fork requires --output')
        fork(args.dataset, args.output, args.association_model)
    elif args.command == 'migrate': print(json.dumps(migrate(args.dataset)))
    elif args.command == 'annotate': annotate(args.dataset, args.association_model, args.batch_size, args.force, args.incremental_evidence, args.require_resource_evidence, args.event_selector, args.process_level_permission, args.require_owned_card,args.actor_policy,args.association_command_view)
    elif args.command == 'diagnose-prefix':
        if args.output is None: parser.error('diagnose-prefix requires --output')
        prefix_diagnose(args.dataset, args.association_model, args.output, args.batch_size)
    elif args.command == 'analyze-errors':
        if args.output is None or args.baseline_nodes is None or args.treatment_nodes is None:
            parser.error('analyze-errors requires --baseline-nodes --treatment-nodes --output')
        native_error_report(args.baseline_nodes, args.treatment_nodes, args.output)
    elif args.command == 'train':
        if args.output is None: parser.error('train requires --output')
        train(args)
    else:
        print((args.dataset / 'progress.json').read_text())


if __name__ == '__main__': main()
