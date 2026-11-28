"""Isolated R0/R1/R2 runs; reuse the live R3 without changing its code or files."""
import argparse
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import native_node_detection as native
from causal_permission_prefix import CausalPermissionPrefix, permission_event_actor
from eval_causal_clone_node_score import replay

ROOT = native.ROOT
FULL = ROOT / 'results/full_experiment/observed_actor_recorded_command_full_v1'
BASE = ROOT / 'data/legacy_orthrus_native_provenance_observed_actor_recorded_command_full_v1'
OUT = ROOT / 'results/full_experiment/component_ablation_recorded_v1'
DATA = ROOT / 'data/component_ablation_recorded_v1'
ORIGINAL_CONNECT = native.connect
REFERENCE_REPORT = ROOT / 'results/diagnostics/observed_actor_recorded_command_clone_full_v1.json'
COMMAND_VIEW = 'recorded_command_v1'


def configure_reference(reference):
    global FULL, BASE, OUT, DATA, REFERENCE_REPORT, COMMAND_VIEW
    if reference == 'recorded_v1':
        FULL = ROOT / 'results/full_experiment/observed_actor_recorded_command_full_v1'
        BASE = ROOT / 'data/legacy_orthrus_native_provenance_observed_actor_recorded_command_full_v1'
        name = 'component_ablation_recorded_v1'
        REFERENCE_REPORT = ROOT / 'results/diagnostics/observed_actor_recorded_command_clone_full_v1.json'
        COMMAND_VIEW = 'recorded_command_v1'
    elif reference == 'observed_best_v1':
        FULL = ROOT / 'results/full_experiment/observed_actor_prior_source_full_v1'
        BASE = ROOT / 'data/legacy_orthrus_native_provenance_observed_actor_full_v1'
        name = 'component_ablation_observed_best_v1'
        REFERENCE_REPORT = ROOT / 'results/diagnostics/observed_actor_clone_full_v1.json'
        COMMAND_VIEW = 'stored_v1'
    else:
        raise ValueError('unknown frozen reference')
    OUT = ROOT / 'results/full_experiment' / name
    DATA = ROOT / 'data' / name


def graph_content_hashes(dataset):
    db = ORIGINAL_CONNECT(dataset)
    try:
        hashes = {}
        for table in ('runs', 'contexts', 'edges', 'truth'):
            digest = hashlib.sha256()
            count = 0
            for row in db.execute(f'SELECT * FROM {table} ORDER BY rowid'):
                digest.update(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode() + b'\n')
                count += 1
            hashes[table] = {'rows': count, 'sha256': digest.hexdigest()}
        return hashes
    finally:
        db.close()


def reuse_runtime():
    source = ROOT / 'results/full_experiment/component_ablation_recorded_v1/R0'
    cfg = json.loads((FULL / 'experiment_contract.json').read_text())['arguments']
    old = json.loads((source / 'experiment_contract.json').read_text())['arguments']
    cfg.update(runtime_only=True, permission_only=False)
    excluded = {'dataset', 'output', 'association_command_view'}
    differences = {k: (cfg.get(k), old.get(k)) for k in cfg.keys() | old.keys()
                   if k not in excluded and cfg.get(k) != old.get(k)}
    if differences:
        raise ValueError(f'runtime configurations differ: {differences}')
    current_hashes, old_hashes = graph_content_hashes(BASE), graph_content_hashes(Path(old['dataset']))
    if current_hashes != old_hashes:
        raise ValueError('runtime graph, splits, contexts or GT differ; refusing reuse')
    report = OUT / 'R0_clone.json'
    if report.exists():
        raise ValueError('refusing existing runtime report')
    result = json.loads((source.parent / 'R0_clone.json').read_text())
    native.dump(report, result)
    native.dump(OUT / 'R0_reuse_proof.json', {'source': str(source), 'reference': str(FULL),
        'excluded_configuration_fields': sorted(excluded), 'graph_hashes': current_hashes,
        'reason': 'same runtime-only config and all non-association graph table contents'})
    print(json.dumps({'phase': 'runtime_reused', 'source': str(source)}), flush=True)


def overlay_connect(dataset, readonly=True):
    marker = Path(dataset) / 'permission_overlay.json'
    if not marker.exists():
        return ORIGINAL_CONNECT(dataset, readonly)
    if not readonly:
        raise ValueError('ablation overlay is read-only; never annotate the original graph')
    info = json.loads(marker.read_text())
    if native.digest(Path(info['source']) / 'dataset_contract.json') != info['source_contract_sha256']:
        raise ValueError('original dataset contract changed after overlay preparation')
    db = ORIGINAL_CONNECT(Path(info['source']))
    db.execute('ATTACH DATABASE ? AS permission_overlay',
               ('file:' + str((Path(dataset) / 'permission.sqlite').resolve()) + '?mode=ro',))
    if info.get('storage')=='sparse_zero':
        db.execute('''CREATE TEMP VIEW association AS
            SELECT a.edge,coalesce(p.vector,zeroblob(length(a.vector))) AS vector,
                coalesce(p.probabilities,zeroblob(length(a.probabilities))) AS probabilities,
                coalesce(p.weights,zeroblob(length(a.weights))) AS weights,
                coalesce(p.support,0.0) AS support,NULL AS top_vector,0.0 AS top_probability
            FROM main.association a LEFT JOIN permission_overlay.association p ON p.edge=a.edge''')
    else:
        db.execute('''CREATE TEMP VIEW association AS
            SELECT edge,vector,probabilities,weights,support,
                   NULL AS top_vector,0.0 AS top_probability
            FROM permission_overlay.association''')
    return db


def uniform_evidence(z, q, length, observable, mode):
    if length < 1 or mode not in ('R1', 'R2'):
        raise ValueError('invalid uniform evidence configuration')
    if q.shape != (len(z),) or not np.isfinite(q).all() or np.any(q < 0) or np.any(q > 1):
        raise ValueError('cache candidate probabilities invalid or misaligned')
    probabilities = (np.full(len(z), 1 / len(z), dtype=np.float32)
                     if mode == 'R1' and len(z) else q.astype(np.float32))
    weights = probabilities / length if observable else np.zeros_like(probabilities)
    vector = weights @ z
    if not np.isfinite(vector).all():
        raise ValueError('nonfinite permission vector')
    return vector, probabilities, weights


def prepare(mode):
    target = DATA / mode
    if target.exists():
        raise ValueError(f'refusing existing cache: {target}')
    if shutil.disk_usage(ROOT).free < 12 * 1024**3:
        raise ValueError('need 12 GiB free before creating independent permission overlays')
    reference = json.loads((FULL / 'experiment_contract.json').read_text())
    model_dir = ROOT / reference['arguments']['association_model']
    contract = native.validate(BASE, model_dir)
    assert contract.get('association_command_view', 'stored_v1') == COMMAND_VIEW
    assert contract['association_actor_policy'] == 'observed_process_v1'
    assert contract['association_observability_gate']
    source = ORIGINAL_CONNECT(BASE)
    total = source.execute('SELECT count(*) FROM edges').fetchone()[0]
    assert source.execute('SELECT count(*) FROM association').fetchone()[0] == total
    target.mkdir(parents=True)
    cache = sqlite3.connect(target / 'permission.sqlite')
    cache.execute('CREATE TABLE association(edge INTEGER PRIMARY KEY,vector BLOB,probabilities BLOB,weights BLOB,support REAL)')
    model = native.FrozenAssociation(model_dir)
    completed = 0
    stats = {}
    try:
        for run, split in source.execute('SELECT run,split FROM runs ORDER BY run').fetchall():
            contexts = {i: json.loads(cards) for i, cards in source.execute('SELECT id,cards FROM contexts WHERE run=?', (run,))}
            encoded, streams, pending = {}, {}, []
            stat = stats.setdefault(split, {'edges': 0, 'active': 0, 'sum_norm': 0., 'sum_q': 0., 'sum_w': 0.})
            cursor = source.execute('''SELECT e.id,e.src,e.dst,e.relation,e.dynamic,e.context,
                e.src_attrs,e.dst_attrs,a.probabilities FROM edges e JOIN main.association a ON a.edge=e.id
                WHERE e.run=? ORDER BY e.ts,e.line''', (run,))
            for edge, src, dst, relation, raw, context, left, right, q_blob in cursor:
                dynamic = json.loads(raw)
                if dynamic['process_family'] == 'runc':
                    vector, q, weights = np.zeros(model.dim), np.empty(0), np.empty(0)
                    support = 0.
                else:
                    dynamic = native.association_event_view(dynamic, json.loads(left), json.loads(right), native.RELATIONS[relation], COMMAND_VIEW)
                    owner = permission_event_actor(src, dst, native.RELATIONS[relation], 'observed_process_v1')
                    prefix = streams.setdefault(owner, CausalPermissionPrefix()).append(dynamic)
                    observable = any(term.startswith('cmd_resource=') for event in prefix for term in event['semantic_terms'])
                    if context not in encoded:
                        encoded[context] = model.encode_context(contexts.get(context, []))[0].numpy()
                    vector, q, weights = uniform_evidence(encoded[context], np.frombuffer(q_blob, dtype='<f2'), len(prefix), observable, mode)
                    support = 1 / len(prefix) if observable and len(q) else 0.
                pending.append((edge, vector.astype('<f2').tobytes(), q.astype('<f2').tobytes(), weights.astype('<f2').tobytes(), support))
                norm = float(np.linalg.norm(vector))
                stat['edges'] += 1; stat['active'] += int(norm > 0)
                stat['sum_norm'] += norm; stat['sum_q'] += float(q.sum()); stat['sum_w'] += float(weights.sum())
                if len(pending) == 4096:
                    cache.executemany('INSERT INTO association VALUES (?,?,?,?,?)', pending)
                    cache.commit(); pending.clear()
            cache.executemany('INSERT INTO association VALUES (?,?,?,?,?)', pending)
            cache.commit()
            completed = cache.execute('SELECT count(*) FROM association').fetchone()[0]
            print(json.dumps({'phase': 'ablation_cache', 'variant': mode, 'run': run, 'completed': completed, 'total': total}), flush=True)
            if shutil.disk_usage(ROOT).free < 6 * 1024**3:
                raise ValueError('disk safety floor reached; no source files deleted')
        assert completed == total
        assert cache.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
    finally:
        cache.close(); source.close()
    native.dump(target / 'dataset_contract.json', {**contract,
        'association_cache': f'{mode}: uniform event attention; original frozen A q for R2, uniform static-card weights for R1',
        'component_ablation': {'variant': mode, 'resource_gate': 'retained in all permission arms',
            'R1': 'r=mean_k(z_k)/prefix_length', 'R2': 'r=sum_k(q_k*z_k)/prefix_length',
            'identity': 'same snapshot catalog, not verified Pod/ServiceAccount ownership',
            'scale_limit': 'R1/R2 differ in evidence mass; report norms, do not claim scale-independent attribution'},
        'permission_overlay_source': str(BASE)})
    native.dump(target / 'permission_overlay.json', {'source': str(BASE), 'rows': total,
        'source_contract_sha256': native.digest(BASE / 'dataset_contract.json'),
        'cache_sha256': native.digest(target / 'permission.sqlite')})
    native.dump(target / 'distribution.json', stats)


def train(mode):
    cfg = json.loads((FULL / 'experiment_contract.json').read_text())['arguments']
    cfg.update(dataset=BASE if mode == 'R0' else DATA / mode, output=OUT / mode,
               runtime_only=mode == 'R0', permission_only=mode != 'R0')
    cfg['resume'] = False
    if mode != 'R0':
        marker = json.loads((DATA / mode / 'permission_overlay.json').read_text())
        assert native.digest(DATA / mode / 'permission.sqlite') == marker['cache_sha256'], 'overlay changed'
    for key in ('dataset', 'association_model', 'output', 'node_ground_truth', 'evaluation_truth',
                'event_selector', 'baseline_nodes', 'treatment_nodes', 'thread_filter',
                'permission_admission', 'frozen_runtime_dir'):
        if cfg.get(key) is not None:
            cfg[key] = Path(cfg[key])
    native.connect = overlay_connect
    native.train(SimpleNamespace(**cfg))


def evaluate(mode):
    native.connect = overlay_connect
    torch.set_num_threads(1)
    run_dir = FULL if mode == 'R3' else OUT / mode
    report = OUT / (mode + '_clone.json')
    if report.exists():
        raise ValueError(f'refusing existing evaluation: {report}')
    if mode == 'R3':
        existing = REFERENCE_REPORT
        result = json.loads(existing.read_text())['permission']
        assert Path(result['run_dir']).resolve() == FULL.resolve()
    else:
        result = replay(run_dir, 'runtime_only' if mode == 'R0' else 'permission_causal_prior_source')
    native.dump(report, result)
    print(json.dumps({'phase': 'ablation_evaluation', 'variant': mode, **result['causal_clone']}), flush=True)


def summarize():
    reports = {mode: json.loads((OUT / (mode + '_clone.json')).read_text()) for mode in ('R0', 'R1', 'R2', 'R3')}
    nodes = {r['causal_clone']['nodes'] for r in reports.values()}
    assert nodes == {20495}, 'different evaluated node populations'
    native.dump(OUT / 'comparison.json', {'scope': 'full data; seed42; exploratory reused test; thresholds benign-validation only',
        'variants': {k: v['causal_clone'] for k, v in reports.items()},
        'scale_warning': 'R1 uniform static prior versus learned q changes mass; consult distribution.json',
        'R3': str(FULL), 'command_view': COMMAND_VIEW})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'train', 'evaluate', 'summarize', 'reuse-runtime'))
    parser.add_argument('variant', nargs='?', choices=('R0', 'R1', 'R2', 'R3'))
    parser.add_argument('--reference', choices=('recorded_v1', 'observed_best_v1'), default='recorded_v1')
    args = parser.parse_args()
    configure_reference(args.reference)
    torch.set_num_threads(1)
    if args.command == 'summarize':
        summarize()
    elif args.command == 'reuse-runtime' and args.reference == 'observed_best_v1' and args.variant == 'R0':
        reuse_runtime()
    elif args.command == 'prepare' and args.variant in ('R1', 'R2'):
        prepare(args.variant)
    elif args.command == 'train' and args.variant in ('R0', 'R1', 'R2'):
        train(args.variant)
    elif args.command == 'evaluate' and args.variant:
        evaluate(args.variant)
    else:
        parser.error('invalid phase/variant')


if __name__ == '__main__':
    main()
