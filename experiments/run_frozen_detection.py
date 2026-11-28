"""Replay the frozen paper detector with its original assets, without retuning."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--word2vec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--split',choices=['val','test'],default='test');args=parser.parse_args()
    if args.output.exists():parser.error('output exists; refusing overwrite')
    if not (args.dataset/'graph.sqlite').is_file():parser.error('compatible graph.sqlite and association cache required')
    methods=json.loads((ROOT/'config/runtime_evaluation.json').read_text())['methods']
    reference=next(r for r in methods if r['method']=='Our method')
    if digest(args.checkpoint)!=reference['checkpoint_sha256']:parser.error('not the frozen paper B checkpoint')
    hashes=json.loads((ROOT/'results/efficiency/protocol.json').read_text())['files_sha256']
    expected=[sha for name,sha in hashes.items() if name.endswith('/observed_actor_prior_source_full_v1/attributes.word2vec')]
    assert len(expected)==1
    if digest(args.word2vec)!=expected[0]:parser.error('not the matching frozen Word2Vec model')
    with (ROOT/'results/runtime/runtime_pr_metrics.csv').open() as stream:
        threshold=float(next(r for r in csv.DictReader(stream) if r['method']=='Our method')['threshold'])
    import torch
    from gensim.models import Word2Vec
    import native_node_detection as n
    torch.set_num_threads(1);torch.manual_seed(42)
    cfg=json.loads((ROOT/'config/frozen_B_contract.json').read_text())['arguments']
    assert cfg['permission_prior_source'] and not cfg['permission_history_edge_features']
    model=n.NodeDetector(128,128,cfg['hidden'],cfg['heads'],cfg['dropout'],aware=True,
        gate_bias=cfg['permission_gate_bias'],preserve_observed_attributes=cfg['preserve_observed_attributes'],
        history_edge_permission=False,prior_source_permission=True).eval().requires_grad_(False)
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True),strict=True)
    assert model.encoder.conv.lin_edge.weight.shape[1]==4
    wv=Word2Vec.load(str(args.word2vec)).wv
    with torch.no_grad():
        loss,scores=n.pass_split(model,args.dataset,args.split,wv,128,256,20,node_score_reducer='max',
            causal_clone_score=True,permission_prior_source_context=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['node_id','split','anomaly_score','predicted_label']);writer.writeheader()
        for node,score in sorted(scores.items()):writer.writerow(dict(node_id=node,split=args.split,anomaly_score=score,predicted_label=int(score>threshold)))
    print(json.dumps(dict(nodes=len(scores),mean_edge_nll=loss,threshold=threshold,training_updates=0,GT_read=False)))


if __name__=='__main__':main()
