"""Loss bookkeeping only: no normalization, sampler changes, or model layers."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

NAMES=('multi','bce','rank')


def weighted_objective(terms,weights):
    if len(weights)!=3 or not all(math.isfinite(w) and w>=0 for w in weights) or not any(weights):
        raise ValueError('three finite nonnegative weights, at least one positive, required')
    return sum(w*term for w,term in zip(weights,terms))


def gradient_probe(terms,parameters,weights):
    parameters=list(parameters);vectors=[]
    for term in terms:
        grads=torch.autograd.grad(term,parameters,retain_graph=True,allow_unused=True) if term.requires_grad else [None]*len(parameters)
        vectors.append(torch.cat([(torch.zeros_like(p) if g is None else g.detach()).flatten() for p,g in zip(parameters,grads)]))
    norms=[float(torch.linalg.vector_norm(v)) for v in vectors]
    result={f'{name}_unweighted_grad_norm':v for name,v in zip(NAMES,norms)}
    result.update({f'{name}_weighted_grad_norm':w*v for name,w,v in zip(NAMES,weights,norms)})
    total=sum(w*v for w,v in zip(weights,vectors));total_norm=float(torch.linalg.vector_norm(total))
    result['combined_shared_grad_norm_before_clip']=total_norm
    result['shared_clip_coefficient']=min(1.,1./(total_norm+1e-6))
    for i,j in ((0,1),(0,2),(1,2)):
        result[f'{NAMES[i]}_{NAMES[j]}_gradient_cosine']=(float(torch.dot(vectors[i],vectors[j]))/(norms[i]*norms[j]) if norms[i]*norms[j]>1e-20 else None)
    return result


class LossRecorder:
    def __init__(self,path,weights,parameters):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=False)
        self.weights=weights;self.parameters=list(parameters);self.trace=hashlib.sha256()
        self.batch_file=(self.path/'batch_losses.csv').open('x',newline='')
        fields=['epoch','step','positive_pairs','bce_pairs','ranking_pairs',*NAMES,
                *[f'weighted_{k}' for k in NAMES],'total','scale','bias']
        self.writer=csv.DictWriter(self.batch_file,fieldnames=fields);self.writer.writeheader()
        self.grad_file=(self.path/'gradient_probes.jsonl').open('x')
        self.epoch_file=(self.path/'epoch_losses.jsonl').open('x')
        self.values=[];self.current_epoch=[];self.steps=0;self.probe_count=0

    def batch(self,epoch,step,terms,scale,bias,positives,relations,hard_relations):
        values=[float(t.detach()) for t in terms]
        if not all(math.isfinite(v) for v in values):raise ValueError('nonfinite loss term')
        total=sum(w*v for w,v in zip(self.weights,values))
        if not math.isfinite(total):raise ValueError('nonfinite weighted loss')
        self.writer.writerow(dict(epoch=epoch,step=step,positive_pairs=len(positives),bce_pairs=len(relations),
            ranking_pairs=len(hard_relations),**dict(zip(NAMES,values)),
            **{f'weighted_{k}':w*v for k,w,v in zip(NAMES,self.weights,values)},
            total=total,scale=float(scale.detach()),bias=float(bias.detach())))
        self.trace.update(json.dumps([epoch,step,positives,relations,hard_relations],separators=(',',':')).encode())
        self.values.append(values);self.current_epoch.append(values);self.steps+=1
        if step==0 and (epoch==1 or epoch%5==0):
            result=dict(epoch=epoch,step=step,**gradient_probe(terms,self.parameters,self.weights))
            self.grad_file.write(json.dumps(result,allow_nan=False)+'\n');self.grad_file.flush();self.probe_count+=1

    def end_epoch(self,epoch):
        data=np.asarray(self.current_epoch);self.current_epoch=[]
        result=dict(epoch=epoch,steps=len(data),terms={name:dict(mean=float(data[:,i].mean()),
            min=float(data[:,i].min()),max=float(data[:,i].max()),std=float(data[:,i].std())) for i,name in enumerate(NAMES)})
        self.epoch_file.write(json.dumps(result,allow_nan=False)+'\n');self.epoch_file.flush();self.batch_file.flush()
        print(json.dumps(dict(phase='loss_terms',**result)),flush=True)

    def close(self):
        data=np.asarray(self.values)
        with (self.path/'summary.json').open('x') as stream:
            json.dump(dict(steps=self.steps,weights=dict(zip(NAMES,self.weights)),
                sample_trace_sha256=self.trace.hexdigest(),gradient_probes=self.probe_count,
                ranking_nonzero_batch_fraction=float((data[:,2]>0).mean()),
                gradient_scope='shared encoder parameters, before clipping; first batch of epoch1 and every5 epochs',
                terms={name:dict(mean=float(data[:,i].mean()),min=float(data[:,i].min()),max=float(data[:,i].max()),
                    p05=float(np.quantile(data[:,i],.05)),p95=float(np.quantile(data[:,i],.95)),std=float(data[:,i].std()))
                       for i,name in enumerate(NAMES)}),stream,indent=2,allow_nan=False)
        self.batch_file.close();self.grad_file.close();self.epoch_file.close()
