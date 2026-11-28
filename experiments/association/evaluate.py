"""Portable frozen-score evaluation with separate Calibration and Evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/association'
sys.path.insert(0,str(ROOT/'src'))
from evaluation_helpers import best_f1_threshold,binary,retrieval_metrics,bm25_matrix,flattened


def rows(path):
    if Path(path).suffix=='.csv':
        with Path(path).open() as stream:return list(csv.DictReader(stream))
    with Path(path).open() as stream:return [json.loads(line) for line in stream if line.strip()]


def write_csv(path,data):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)


def export(name,output,calibration,score,ids,extra):
    directory=output/name;directory.mkdir()
    pairs=rows(DATA/'calibration_pairs.csv');values=score(calibration,pairs)
    labels=np.array([int(r['label']) for r in pairs]);threshold=best_f1_threshold(values,labels)
    mapping=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-8,random_state=42).fit(values[:,None],labels)
    slope=float(mapping.coef_[0,0]);intercept=float(mapping.intercept_[0])
    (directory/'calibration_frozen.json').write_text(json.dumps(dict(threshold=threshold,calibration_metrics=binary(values,labels,threshold),
        probability_slope=slope,probability_intercept=intercept,score_definition='larger means stronger match; score >= threshold',**extra),indent=2))
    write_csv(directory/'calibration_scores.csv',[dict(r,score=float(v)) for r,v in zip(pairs,values)])
    # No Evaluation inputs/labels are loaded until calibration has been frozen.
    episodes=rows(DATA/'evaluation_feature_inputs.jsonl');pairs=rows(DATA/'evaluation_pairs.csv');values=score(episodes,pairs)
    labels=np.array([int(r['label']) for r in pairs]);rank=[]
    for query in ids:
        selected=[i for i,r in enumerate(pairs) if r['permission_id']==query]
        rank.append(dict(permission_id=query,**retrieval_metrics(labels[selected],values[selected],[pairs[i]['window_id'] for i in selected])))
    logits=slope*values+intercept
    result=dict(method=name,**binary(values,labels,threshold),mrr=float(np.mean([r['mrr'] for r in rank])),
        ap=float(average_precision_score(labels,values)),macro_query_ap=float(np.mean([r['ap'] for r in rank])),
        **{f'recall_at_{k}':float(np.mean([r[f'recall_at_{k}'] for r in rank])) for k in (1,5,10)},
        bce=float(np.mean(np.logaddexp(0,logits)-labels*logits)),brier=float(np.mean((expit(logits)-labels)**2)),threshold=threshold)
    write_csv(directory/'evaluation_scores.csv',[dict(r,score=float(v),predicted_label=int(v>=threshold),calibrated_probability=float(p)) for r,v,p in zip(pairs,values,expit(logits))])
    write_csv(directory/'per_query_metrics.csv',rank)
    (directory/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path);parser.add_argument('--lexical',action='store_true')
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if not args.checkpoint and not args.lexical:parser.error('choose --checkpoint and/or --lexical')
    args.output.mkdir(parents=True,exist_ok=False)
    from train_association import static_tokens,event_tokens
    catalog=rows(DATA/'query_catalog.jsonl');ids=[r['capability_id'] for r in catalog];calibration=rows(DATA/'calibration_feature_inputs.jsonl')
    if args.lexical:
        train=rows(DATA/'training_feature_inputs.jsonl')
        texts=lambda eps:[' '.join(t for e in r['sysdig_support'] for t in event_tokens(e)) for r in eps]
        queries=[' '.join(static_tokens(r)) for r in catalog]
        tfidf=TfidfVectorizer(lowercase=True,token_pattern=r'(?u)\b[a-z][a-z0-9_]*\b',norm='l2').fit(queries+texts(train))
        counter=CountVectorizer(lowercase=True,token_pattern=r'(?u)\b[a-z][a-z0-9_]*\b',vocabulary=tfidf.vocabulary_)
        train_counts=counter.transform(texts(train));qc=counter.transform(queries);qt=tfidf.transform(queries)
        for name in ('tfidf','bm25'):
            def score(eps,pairs,method=name):
                matrix=(qt@tfidf.transform(texts(eps)).T).toarray() if method=='tfidf' else bm25_matrix(train_counts,counter.transform(texts(eps)),qc,k1=1.5,b=.75)[0]
                return flattened(matrix,pairs,ids,[r['episode_id'] for r in eps])
            export(name,args.output,calibration,score,ids,dict(fit='Training only',BM25_k1=1.5,BM25_b=.75))
    if args.checkpoint:
        import torch
        from train_association import PermissionGraphEncoder,SysdigSequenceEncoder
        from train_association_v4 import encode_cap_vectors,encode_chunk_vectors
        torch.set_num_threads(1)
        state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        assert state['event_vocab']==json.loads((DATA/'training_event_vocab.json').read_text()),'not this Training-only vocabulary'
        graph=PermissionGraphEncoder(len(state['static_vocab']),state['dim']).eval().requires_grad_(False)
        sequence=SysdigSequenceEncoder(len(state['event_vocab']),state['dim']).eval().requires_grad_(False)
        graph.load_state_dict(state['graph_encoder']);sequence.load_state_dict(state['sysdig_encoder'])
        z=encode_cap_vectors(graph,catalog,state['static_vocab'],torch.device('cpu'),128);matrix=np.stack([z[k] for k in ids])
        def score(eps,pairs):
            v=encode_chunk_vectors(sequence,eps,state['event_vocab'],torch.device('cpu'),128)
            scores=np.column_stack([np.max(matrix@v[r['episode_id']].T,axis=1)/state['temperature'] for r in eps])
            return flattened(scores,pairs,ids,[r['episode_id'] for r in eps])
        with args.checkpoint.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        export('JANUS',args.output,calibration,score,ids,dict(checkpoint_sha256=sha,score='max_chunk(dot)/T; before native BCE affine head'))


if __name__=='__main__':main()
