"""Replay frozen B checkpoints with causal parent-to-child CLONE scoring."""
import argparse
import json
from pathlib import Path

import torch
from gensim.models import Word2Vec

from native_node_detection import (FrozenAssociation, NodeDetector, evaluation_truth,
                                   metrics, pass_split, validation_threshold)


def replay(run_dir, name, node_output=None, validation_output=None):
    if node_output is not None and Path(node_output).exists():
        raise ValueError('refusing existing node export')
    if validation_output is not None and Path(validation_output).exists():
        raise ValueError('refusing existing validation export')
    contract = json.loads((run_dir / 'experiment_contract.json').read_text())
    cfg = contract['arguments']
    if cfg['node_score_reducer'] != 'max' or cfg.get('balanced_relations'):
        raise ValueError('requires the unbalanced max-score experiment')
    dataset = Path(cfg['dataset'])
    dim = FrozenAssociation(Path(cfg['association_model'])).dim
    aware = name != 'runtime_only'
    model = NodeDetector(cfg['hidden'], dim, cfg['hidden'], cfg['heads'], cfg['dropout'],
                         aware=aware, gate_bias=cfg['permission_gate_bias'],
                         preserve_observed_attributes=cfg['preserve_observed_attributes'],
                         history_edge_permission=cfg.get('permission_history_edge_features', False),
                         prior_source_permission=cfg.get('permission_prior_source', False),
                         behavior_target_prediction=cfg.get('behavior_target_prediction', False),
                         causal_target_prediction=cfg.get('causal_target_prediction', False),
                         prior_concat_fusion=cfg.get('prior_concat_fusion', False))
    model.load_state_dict(torch.load(run_dir / (name + '.pt'), map_location='cpu', weights_only=True))
    wv = Word2Vec.load(str(run_dir / 'attributes.word2vec')).wv
    common = dict(node_score_reducer='max',
                  permission_prior_source_context=cfg.get('permission_prior_source_context', False),
                  same_batch_permission_context=cfg.get('same_batch_permission_context', False),
                  permission_prior_clone_lineage=cfg.get('permission_prior_clone_lineage', False),
                  causal_clone_score=True)
    print(json.dumps({'phase': 'validation', 'variant': name}), flush=True)
    val_returned = pass_split(model, dataset, 'val', wv, dim, cfg['batch_size'], cfg['neighbors'],
                              return_support=validation_output is not None, **common)
    val = val_returned[1]
    threshold = validation_threshold(val, cfg['threshold_quantile'])
    if validation_output is not None:
        with Path(validation_output).open('x') as handle:
            for node in sorted(val):
                handle.write(json.dumps({'node_id':node,'score':val[node],
                    'max_loss_relation':val_returned[2].get(node)})+'\n')
    print(json.dumps({'phase': 'test', 'variant': name, 'threshold': threshold}), flush=True)
    returned = pass_split(model, dataset, 'test', wv, dim, cfg['batch_size'], cfg['neighbors'],
                          return_support=node_output is not None, **common)
    test = returned[1]
    truth, _ = evaluation_truth(dataset)
    nodes = sorted(test.keys() & truth.keys())
    result = metrics([truth[n] for n in nodes], [test[n] for n in nodes], threshold, nodes)
    if node_output is not None:
        from native_node_detection import prediction
        with Path(node_output).open('x') as handle:
            for node in nodes:
                handle.write(json.dumps({'node_id':node,'label':truth[node],
                    'score':test[node],'prediction':int(prediction(test[node],node,threshold)),
                    'max_loss_relation':returned[2].get(node),
                    'threshold':threshold,'scoring':'max plus causal CLONE'})+'\n')
    original = json.loads((run_dir / 'metrics.json').read_text())[name]
    return {'run_dir': str(run_dir), 'original': original, 'causal_clone': result,
            'delta': {key: result[key] - original[key] for key in ('tp', 'fp', 'fn', 'f1', 'mcc')}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runtime_dir', type=Path)
    parser.add_argument('permission_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reuse-runtime', action='store_true',
                        help='runtime_dir is an existing CLONE report; retain its frozen runtime result')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f'refusing to overwrite: {args.output}')
    torch.set_num_threads(1)
    runtime = (json.loads(args.runtime_dir.read_text())['runtime'] if args.reuse_runtime
               else replay(args.runtime_dir, 'runtime_only'))
    permission = replay(args.permission_dir, 'permission_causal_prior_source')
    if runtime['causal_clone']['nodes'] != permission['causal_clone']['nodes']:
        raise ValueError('runtime and permission node sets differ')
    result = {'method': 'causal CLONE-time parent max; thresholds from benign validation',
              'runtime': runtime, 'permission': permission}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'phase': 'completed', 'output': str(args.output),
                      'runtime': runtime['causal_clone'], 'permission': permission['causal_clone']}), flush=True)


if __name__ == '__main__':
    main()
