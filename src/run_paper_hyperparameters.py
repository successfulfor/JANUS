"""Pre-registered one-factor sensitivity; six A fits, two frozen-B replays."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/hyperparameters/paper_v1'
BEST = ROOT / 'results/full_experiment/observed_actor_prior_source_full_v1'
A = ROOT / 'results/full_experiment/association_prefix_observed_actor_v1'
PAIRS = ROOT / 'data/full_experiment/association_prefix_observed_actor_v1'
BASE = {'dim': 128, 'temperature': .12, 'hard_negative_ratio': .5}
GRIDS = {'dim': [64, 128, 256], 'temperature': [.07, .12, .20], 'hard_negative_ratio': [.25, .5, .75]}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def variants():
    return [(name, value, {**BASE, name: value}) for name, values in GRIDS.items()
            for value in values if value != BASE[name]]


def a_row(name, value, directory):
    report = json.loads((directory / 'metrics.json').read_text())
    calibration = json.loads((directory / 'operating_point.json').read_text())
    if calibration['test_evaluated']:
        raise ValueError('A sweep must be validation only')
    evidence = report['metrics']['val']['evidence']
    retrieval = report['metrics']['val']['retrieval']
    holdout = calibration['validation_round_holdout']
    return {'parameter': name, 'value': value, 'scope': 'A train/validation',
            'precision': evidence['precision'], 'recall': evidence['recall'], 'f1': evidence['f1'],
            'mcc': '', 'auprc': '', 'recall_at_1': retrieval['recall_at_1'], 'mrr': retrieval['mrr'],
            'calibration_val_f1': calibration['validation']['f1'],
            'round_holdout_f1_mean': statistics.mean(v['f1'] for v in holdout.values()) if holdout else '',
            'source': str(directory)}


def b_worker(neighbors, output):
    import resource
    import numpy as np
    import torch
    from gensim.models import Word2Vec
    import native_node_detection as n

    torch.set_num_threads(1); torch.manual_seed(42)
    cfg = json.loads((BEST / 'experiment_contract.json').read_text())['arguments']
    dataset = ROOT / cfg['dataset']
    checkpoint = BEST / 'permission_causal_prior_source.pt'
    before = digest(checkpoint)
    model = n.NodeDetector(128, 128, cfg['hidden'], cfg['heads'], cfg['dropout'], aware=True,
        gate_bias=cfg['permission_gate_bias'], preserve_observed_attributes=cfg['preserve_observed_attributes'],
        prior_source_permission=True).eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    wv = Word2Vec.load(str(BEST / 'attributes.word2vec')).wv
    output.mkdir(exist_ok=False)
    common = dict(node_score_reducer='max', permission_prior_source_context=True, causal_clone_score=True)
    times = {}
    with torch.no_grad():
        print(json.dumps({'phase': 'benign_validation', 'neighbors': neighbors}), flush=True)
        start = time.perf_counter()
        _, val = n.pass_split(model, dataset, 'val', wv, 128, cfg['batch_size'], neighbors, **common)
        times['val_seconds'] = time.perf_counter()-start
        if not np.isfinite(list(val.values())).all():
            raise ValueError('nonfinite validation scores')
        threshold = n.validation_threshold(val, cfg['threshold_quantile'])
        save(output / 'validation_frozen.json', {'threshold': threshold, 'quantile': cfg['threshold_quantile'],
            'neighbors': neighbors, 'test_read': False, 'selection': 'pre-registered grid, not test tuning'})
        print(json.dumps({'phase': 'test_after_threshold_frozen', 'neighbors': neighbors, **times}), flush=True)
        start = time.perf_counter()
        _, test = n.pass_split(model, dataset, 'test', wv, 128, cfg['batch_size'], neighbors, **common)
        times['test_seconds'] = time.perf_counter()-start
    if not np.isfinite(list(test.values())).all() or digest(checkpoint) != before:
        raise ValueError('nonfinite test scores or frozen checkpoint changed')
    # Labels are first read after both scores and the benign threshold are frozen.
    truth, _ = n.evaluation_truth(dataset)
    nodes = sorted(test.keys() & truth.keys())
    if len(nodes) != 20495:
        raise ValueError('test evaluation population differs')
    save(output / 'metrics.json', {'metrics': n.metrics([truth[v] for v in nodes], [test[v] for v in nodes], threshold, nodes),
        **times, 'peak_rss_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        'B_sha256': before, 'training_updates': 0, 'neighbors': neighbors,
        'scope': 'frozen-checkpoint inference-neighborhood sensitivity, not retrained-model sensitivity',
        'test_labels_used_for_selection': False})


def summarize(out):
    rows = []
    for name, values in GRIDS.items():
        for value in values:
            directory = A if value == BASE[name] else out / f'A_{name}_{value}'
            rows.append(a_row(name, value, directory))
    baseline = json.loads((ROOT / 'results/diagnostics/observed_actor_clone_full_v1.json').read_text())['permission']['causal_clone']
    for value in (10, 20, 40):
        directory = out / f'B_neighbors_{value}'
        metrics = baseline if value == 20 else json.loads((directory / 'metrics.json').read_text())['metrics']
        rows.append({'parameter': 'inference_neighbors', 'value': value, 'scope': 'B fixed full test, benign-val threshold',
            **{key: metrics[key] for key in ('precision', 'recall', 'f1', 'mcc', 'auprc')},
            'recall_at_1': '', 'mrr': '', 'calibration_val_f1': '', 'round_holdout_f1_mean': '',
            'source': str(BEST if value == 20 else directory)})
    save(out / 'summary.json', {'rows': rows, 'default_unchanged': True, 'best_on_test_selected': False,
        'limitations': 'Single seed; A validation only, not B gains from new A. B grid changes inference only. Historical test is exploratory.'})
    with (out / 'summary.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    for ax, name in zip(axes, [*GRIDS, 'inference_neighbors']):
        subset = [r for r in rows if r['parameter'] == name]
        ax.plot([r['value'] for r in subset], [r['f1'] for r in subset], 'o-', label='Association val F1' if name in GRIDS else 'Node F1')
        if name == 'inference_neighbors':
            ax.plot([r['value'] for r in subset], [r['mcc'] for r in subset], 's-', label='Node MCC')
        ax.set_xlabel(name); ax.set_ylim(0, 1); ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / 'sensitivity.pdf'); fig.savefig(out / 'sensitivity.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b-neighbors', type=int, choices=(10, 40))
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    if args.b_neighbors:
        b_worker(args.b_neighbors, args.output)
        return
    if not (ROOT / 'results/performance/best_permission_v1/summary.json').is_file():
        raise ValueError('performance supplement must complete first; avoid measurement contention')
    original = json.loads((A / 'training_contract.json').read_text())['arguments']
    if any(original[key] != value for key, value in BASE.items()) or original['epochs'] != 50 or original['seed'] != 42:
        raise ValueError('retained default A configuration differs')
    calibration = json.loads((A / 'operating_point.json').read_text())
    if calibration['model_sha256'] != digest(A / 'model.pt') or calibration['pair_dataset_report_sha256'] != digest(PAIRS / 'dataset_report.json'):
        raise ValueError('retained A data/checkpoint contract differs')
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / 'protocol.json', {'A': str(A), 'B': str(BEST), 'pair_dir': str(PAIRS),
        'grid_A': GRIDS, 'grid_B_inference_neighbors': [10, 20, 40], 'default_A': BASE,
        'defaults_unchanged': True, 'epochs_A': 50, 'seed': 42, 'new_B_training': False,
        'A_train_source_sha256': digest(ROOT / 'src/train_association_v4.py'),
        'input_hashes': {name: digest(PAIRS / name) for name in ('dataset_report.json', 'capabilities.jsonl', 'episodes.jsonl', 'pairs.jsonl')},
        'limitations': 'A only validation, B fixed test after benign val; no test-driven grid/parameter selection; single seed.'})
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    for name, value, params in variants():
        directory = args.output / f'A_{name}_{value}'
        command = [sys.executable, 'src/train_association_v4.py', '--pair-dir', str(PAIRS), '--output-dir', str(directory),
            '--epochs', '50', '--batch-size', '24', '--learning-rate', '.001', '--seed', '42', '--device', 'cpu',
            '--hard-margin', '.15', '--validation-only']
        for key, item in params.items():
            command.extend(['--'+key.replace('_', '-'), str(item)])
        print(json.dumps({'phase': 'A_training', 'parameter': name, 'value': value}), flush=True)
        with (args.output / f'A_{name}_{value}.log').open('x') as log:
            started = time.perf_counter()
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            train_seconds = time.perf_counter()-started
            started = time.perf_counter()
            subprocess.run([sys.executable, 'src/calibrate_association.py', '--pair-dir', str(PAIRS),
                '--model-dir', str(directory), '--output', str(directory/'operating_point.json'), '--validation-only'],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        save(directory/'timing.json', {'train_process_seconds': train_seconds,
            'calibration_process_seconds': time.perf_counter()-started,
            'scope': 'process wall time includes loading/evaluation/serialization, not kernel-only training'})
        print(json.dumps({'phase': 'A_complete', **a_row(name, value, directory)}), flush=True)
    for neighbors in (10, 40):
        print(json.dumps({'phase': 'B_replay', 'neighbors': neighbors}), flush=True)
        with (args.output / f'B_neighbors_{neighbors}.log').open('x') as log:
            subprocess.run([sys.executable, __file__, '--b-neighbors', str(neighbors), '--output',
                str(args.output/f'B_neighbors_{neighbors}')], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    summarize(args.output)
    print(json.dumps({'phase': 'completed', 'output': str(args.output)}), flush=True)


if __name__ == '__main__':
    main()
