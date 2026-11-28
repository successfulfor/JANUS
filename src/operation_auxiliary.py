"""Training-only field supervision from existing verified positive associations."""
import torch
from torch import nn
from torch.nn import functional as F

from train_association import sequence_batch, unit_tokens

FIELDS = (0, 2, 3)  # verb, resource, subresource; no inferred identity or scope targets.


def add_operation_heads(graph, dim):
    graph.operation_heads = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in FIELDS])


def operation_catalog(caps):
    return [sorted({unit_tokens(c)[field] for c in caps}) for field in FIELDS]


def operation_loss(graph, sequence, caps, episodes, catalog, static_vocab, event_vocab, device, temperature):
    if temperature <= 0 or not caps or len(caps) != len(episodes):
        raise ValueError('invalid positive operation batch')
    if len(catalog) != len(FIELDS) or len(graph.operation_heads) != len(FIELDS):
        raise ValueError('operation field catalog/head count differs')
    if any(not e.get('sysdig_support') or len(e['sysdig_support']) > 32 for e in episodes):
        raise ValueError('operation auxiliary requires verified single-prefix positive episodes')
    pooled = sequence(*sequence_batch(episodes, event_vocab, device))
    losses = []
    for head, field, tokens in zip(graph.operation_heads, FIELDS, catalog):
        if not tokens or any(token not in static_vocab for token in tokens):
            raise ValueError('operation target vocabulary is incomplete')
        token_ids = torch.tensor([static_vocab[t] for t in tokens], device=device)
        prototypes = F.normalize(graph.embedding(token_ids, torch.arange(len(tokens), device=device)), dim=-1)
        targets = torch.tensor([tokens.index(unit_tokens(cap)[field]) for cap in caps], device=device)
        logits = F.normalize(head(pooled), dim=-1) @ prototypes.T / temperature
        losses.append(F.cross_entropy(logits, targets))
    return torch.stack(losses).mean()
