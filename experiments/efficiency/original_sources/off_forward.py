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
    if self.prior_permission is not None and self.prior_source_permission:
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
