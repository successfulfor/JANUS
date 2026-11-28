"""Shared train/inference late-interaction score with a learned null witness."""
import torch
from torch import nn
from torch.nn import functional as F
from train_association import PermissionGraphEncoder, unit_tokens, ids


class FinePermissionGraph(PermissionGraphEncoder):
    def __init__(self,vocab_size,dim):
        super().__init__(vocab_size,dim)
        self.null_evidence=nn.Parameter(torch.randn(dim)*.01)


def encode_units(graph,caps,vocab,device):
    packed=[];offsets=[]
    for cap in caps:
        for token in unit_tokens(cap):
            offsets.append(len(packed));packed.extend(ids([token],vocab))
    return F.normalize(graph.embedding(torch.tensor(packed,device=device),
        torch.tensor(offsets,device=device)).reshape(len(caps),6,-1),dim=-1)


def late_score(z,units,events,mask,null,temperature):
    """Card x chunk logits; only already-observed masked events participate."""
    if temperature<=0 or not mask.any(dim=1).all():raise ValueError('invalid temperature or empty evidence')
    alpha=torch.softmax(torch.einsum('kd,kud->ku',z,units),dim=-1)
    similarity=torch.einsum('kud,bld->kbul',units,events)
    maxima=similarity.masked_fill(~mask[None,:,None,:],-1e9).max(dim=-1).values
    null_similarity=torch.einsum('kud,d->ku',units,F.normalize(null,dim=0))
    score=((maxima-null_similarity[:,None,:])*alpha[:,None,:]).sum(dim=-1)/temperature
    return score


def late_attention(z,units,events,mask,temperature):
    alpha=torch.softmax(torch.einsum('kd,kud->ku',z,units),dim=-1)
    sim=torch.einsum('kud,ld->kul',units,events)/temperature
    per_unit=torch.softmax(sim.masked_fill(~mask[None,None,:],-1e9),dim=-1)
    return (alpha[:,:,None]*per_unit).sum(dim=1)
