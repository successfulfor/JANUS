"""Optional pretrained static token features with one shared learned projection."""
import torch
from torch import nn
from torch.nn import functional as F

VERSION = 'minilm_shared_projection_v1'


class SemanticEmbeddingBag(nn.Module):
    def __init__(self, features, dim):
        super().__init__()
        if features.ndim != 2 or not torch.isfinite(features).all():
            raise ValueError('invalid pretrained static token features')
        self.register_buffer('features', features.detach().clone())
        self.projection = nn.Linear(features.shape[1], dim, bias=False)

    def forward(self, token_ids, offsets):
        return F.embedding_bag(token_ids, self.projection(self.features), offsets, mode='mean')


def semantic_graph(features, dim):
    from train_association import PermissionGraphEncoder
    graph = PermissionGraphEncoder(len(features), dim)
    graph.embedding = SemanticEmbeddingBag(features, dim)
    return graph


def graph_from_state(state):
    from train_association import PermissionGraphEncoder
    version = state.get('static_encoder_version', 'token_table_v1')
    if version == VERSION:
        graph = semantic_graph(state['graph_encoder']['embedding.features'], state['dim'])
        auxiliary = state.get('operation_auxiliary_version')
        if auxiliary is not None:
            if auxiliary != 'positive_field_ce_v1':
                raise ValueError('unsupported operation auxiliary version')
            from operation_auxiliary import add_operation_heads
            add_operation_heads(graph, state['dim'])
        return graph
    if version != 'token_table_v1':
        raise ValueError('unsupported static encoder version: ' + version)
    return PermissionGraphEncoder(len(state['static_vocab']), state['dim'])
