def pass_split(model, dataset, split, wv, permission_dim, batch_size, neighbors, optimizer=None,
               node_score_reducer='max', excluded=frozenset(), permission_min_confidence=0.,
               confidence_aware_permission=False, top_card_permission=False, edge_min_local_evidence=0.,
               return_conditioning=False, return_support=False, command_context=False,
               matched_causal_history=False, permission_lineage_context=False,
               permission_prior_source_context=False, permission_prior_clone_lineage=False,
               same_batch_permission_context=False, admitted_edges=None, current_endpoint_features=False,
               causal_clone_score=False, edge_records=None, edge_callback=None, max_runs=None):
    """Bounded autograd batches, previous-batch-only graph, all nodes scored.

    SQLite is the disk-backed event/permission cache; graph state is O(nodes*K),
    not O(total events) and carries no cross-batch autograd history.
    """
    if node_score_reducer not in {'max', 'mean', 'top3'}: raise ValueError('unknown node score reducer')
    if causal_clone_score and node_score_reducer != 'max': raise ValueError('causal clone score requires max reducer')
    if same_batch_permission_context and not permission_prior_source_context:
        raise ValueError('same-batch permission requires causal prior-source context')
    if edge_callback is not None and (optimizer is not None or not model.capture_source or not model.prior_source_permission or not permission_prior_source_context):
        raise ValueError('edge callback requires frozen prior-source B with source capture and causal context')
    db = connect(dataset); total_loss = 0.; total_events = 0; scores = {}; support_relations = {}
    overlay_marker=Path(dataset)/'permission_overlay.json'
    sparse_overlay=overlay_marker.is_file() and json.loads(overlay_marker.read_text()).get('storage')=='sparse_zero'
    # Sparse view covers every source edge; INNER JOIN lets SQLite push down IDs
    # instead of materializing millions of zero rows for each history batch.
    history_join='JOIN' if sparse_overlay else 'LEFT JOIN'
    actor_contract=Path(dataset)/'dataset_contract.json'
    actor_policy=(json.loads(actor_contract.read_text()) if actor_contract.is_file() else {}).get('association_actor_policy','mapped_source_v1')
    if actor_policy not in ACTOR_POLICIES: db.close(); raise ValueError('unknown annotation actor policy')
    if actor_policy=='observed_process_v1' and model.aware and (not model.prior_source_permission or not permission_prior_source_context or
            same_batch_permission_context or permission_prior_clone_lineage or permission_lineage_context):
        db.close(); raise ValueError('observed-process policy requires isolated prior-source context, without lineage/same-batch variants')
    conditioning = defaultdict(list); conditioning_batches = 0; conditioning_active_batches = 0
    model.train(optimizer is not None)
    try:
        runs = db.execute('SELECT run FROM runs WHERE split=? ORDER BY run', (split,)).fetchall()
        for run, in runs[:max_runs] if max_runs is not None else runs:
            ids = [r[0] for r in db.execute('SELECT src FROM edges WHERE run=? UNION SELECT dst FROM edges WHERE run=?', (run, run))]
            lookup = {node: i for i, node in enumerate(ids)}
            loader = LastNeighborLoader(len(ids), neighbors)
            attrs = torch.zeros(len(ids), wv.vector_size)
            observed = {}
            initialized = set()
            # The upstream loader produces local encounter IDs; map those to
            # immutable disk IDs, without retaining event tensors in memory.
            encounter_ids = []
            # Cache only the most recent, same-snapshot source context.  It is
            # read before the current edge is scored and updated afterwards.
            prior_source_context = {}
            capture_candidates=bool(getattr(model,'capture_permission_candidates',False))
            candidate_encoder=FrozenAssociation(Path(json.loads(actor_contract.read_text())['association_model'])) if capture_candidates else None
            candidate_catalog={}
            prior_card_context = {} if edge_callback is not None else None
            lineage = CausalPermissionLineage() if permission_lineage_context and model.permission is not None else None
            lineage_by_edge = {}
            cursor = db.execute('''SELECT e.id,e.src,e.dst,e.relation,e.src_attrs,e.dst_attrs,e.context,e.ts,e.dynamic
                FROM edges e WHERE e.run=? ORDER BY e.ts,e.line''', (run,))
            batches = (matched_causal_batches(cursor, batch_size, excluded) if matched_causal_history
                       else ((batch, None, True) for batch in
                             (causal_batches(cursor, batch_size) if command_context
                              else iter(lambda: cursor.fetchmany(batch_size), []))))
            accumulating = False
            for raw_batch, group_size, update_now in batches:
                batch = [edge for edge in raw_batch if edge[0] not in excluded]
                if not batch:
                    continue
                if current_endpoint_features:
                    initialize_encountered_attributes(attrs, lookup, batch, initialized, wv, command_context)
                src = torch.tensor([lookup[e[1]] for e in batch]); dst = torch.tensor([lookup[e[2]] for e in batch])
                targets = torch.tensor([e[3] for e in batch])
                # Do not expose the current event's command, pathname or endpoint
                # while predicting its relation. These attributes become state only
                # after the edge has been scored, just like the relation itself.
                n_id, edge_index, eids = loader(torch.cat((src, dst)).unique())
                local = torch.full((len(ids),), -1, dtype=torch.long); local[n_id] = torch.arange(len(n_id))
                wanted = {encounter_ids[int(i)] for i in eids}
                if model.edge_conditioned_permission or model.prior_source_permission or lineage is not None:
                    wanted.update(edge[0] for edge in batch)
                wanted = sorted(wanted)
                _rq4_start('history_io')
                history = {}
                for offset in range(0, len(wanted), 500):
                    subset = wanted[offset:offset + 500]
                    sql = 'SELECT e.id,e.relation,a.vector,a.probabilities,a.weights,a.top_vector,a.top_probability,e.src FROM edges e ' + history_join + ' association a ON a.edge=e.id WHERE e.id IN (' + ','.join('?' for _ in subset) + ')'
                    history.update({i: (r, b'\0' * len(v) if admitted_edges is not None and i not in admitted_edges and v is not None else v,
                                        q, w, top, top_q, owner)
                                    for i, r, v, q, w, top, top_q, owner in db.execute(sql, subset)})
                _rq4_stop('history_io')
                rel = torch.tensor([history[encounter_ids[int(i)]][0] for i in eids], dtype=torch.long)
                history_sources = (torch.tensor([int(local[lookup[history[encounter_ids[int(i)]][6]]]) for i in eids], dtype=torch.long)
                                   if model.permission_source_only else None)
                _rq4_start('permission_prepare')
                perm = np.zeros((len(eids), permission_dim), dtype=np.float32)
                current_perm = np.zeros((len(batch), permission_dim), dtype=np.float32)
                if capture_candidates:model.permission_candidates=[None]*len(batch)
                prior_cards = np.zeros((len(batch), permission_dim), dtype=np.float32) if edge_callback is not None else None
                prior_q = np.zeros(len(batch), dtype=np.float32) if edge_callback is not None else None
                confidence = np.zeros(len(eids), dtype=np.float32)
                if model.permission is not None or model.history_edge_projection is not None or model.history_attention_bias is not None or model.history_message_film is not None:
                    for j, i in enumerate(eids):
                        edge_id = encounter_ids[int(i)]
                        value, probabilities, weights, top_vector, top_probability = history[edge_id][1:6]
                        if value is None: raise ValueError('missing frozen A annotation; refusing runtime-only fallback')
                        global_confidence = (float(np.frombuffer(probabilities, dtype='<f2').max())
                                             if probabilities else 0.)
                        if edge_id in lineage_by_edge:
                            value, global_confidence = lineage_by_edge[edge_id]
                        if global_confidence >= permission_min_confidence:
                            if top_card_permission:
                                if top_vector is None: raise ValueError('top-card cache is incomplete; run annotate-node-detection')
                                if top_probability:
                                    perm[j] = np.frombuffer(top_vector, dtype='<f2')
                                    confidence[j] = min(1., float(top_probability))
                            elif confidence_aware_permission:
                                local_confidence = min(1., float(np.frombuffer(weights, dtype='<f2').sum())) if weights else 0.
                                if local_confidence:
                                    perm[j] = np.frombuffer(value, dtype='<f2') / local_confidence
                                    confidence[j] = local_confidence
                            else:
                                perm[j] = np.frombuffer(value, dtype='<f2')
                if model.prior_source_permission:
                    local_prior = {}
                    for j, row in enumerate(batch):
                        # Experimental replay: earlier rows may condition later
                        # rows, but the current row never sees its own A output.
                        previous = (local_prior.get(row[1], prior_source_context.get(row[1]))
                                    if same_batch_permission_context else prior_source_context.get(row[1]))
                        if permission_prior_source_context:
                            if previous is not None and previous[0] == row[6] and 0 <= row[7] - previous[1] <= 1_000_000_000:
                                current_perm[j] = previous[2]
                                if capture_candidates:
                                    context=row[6]
                                    if context not in candidate_catalog:
                                        cards=json.loads(db.execute('SELECT cards FROM contexts WHERE id=?',(context,)).fetchone()[0])
                                        candidate_catalog[context]=candidate_encoder.encode_context(cards)[0].numpy()
                                    z=candidate_catalog[context];weights=previous[3]
                                    if len(z)!=len(weights):raise ValueError('candidate IDs/order differ from frozen weights')
                                    model.permission_candidates[j]=(z,weights)
                            if prior_card_context is not None:
                                card = prior_card_context.get(row[1])
                                if card is not None and card[0] == row[6] and 0 <= row[7] - card[1] <= 1_000_000_000:
                                    prior_cards[j], prior_q[j] = card[2], card[3]
                            if same_batch_permission_context:
                                value = history[row[0]][1]
                                if value is None: raise ValueError('missing frozen A annotation')
                                if any(value):
                                    local_prior[row[1]] = (row[6], row[7], np.frombuffer(value, dtype='<f2').copy())
                                if permission_prior_clone_lineage and row[3] == RELATIONS.index('CLONE') and ':actor:' in row[2]:
                                    parent = local_prior.get(row[1], prior_source_context.get(row[1]))
                                    if parent is not None and parent[0] == row[6] and 0 <= row[7] - parent[1] <= 1_000_000_000:
                                        local_prior[row[2]] = parent
                        else:
                            if previous is not None and previous[0] == row[6]:
                                current_perm[j] = previous[1]
                            value, probabilities = history[row[0]][1:3]
                            if value is None:
                                raise ValueError('missing frozen A annotation for prior-source cache')
                            prior_confidence = (float(np.frombuffer(probabilities, dtype='<f2').max())
                                                if probabilities else 0.)
                            prior_source_context[row[1]] = (row[6],
                                np.frombuffer(value, dtype='<f2').copy()
                                if prior_confidence >= permission_min_confidence else np.zeros(permission_dim, dtype=np.float32))
                if model.edge_conditioned_permission:
                    for j, row in enumerate(batch):
                        value, probabilities, weights = history[row[0]][1:4]
                        if value is None: raise ValueError('missing frozen A annotation for current edge')
                        # Admit only frozen-A evidence that is both relevant to
                        # the prefix and locally supported by this current edge.
                        edge_confidence = (float(np.frombuffer(probabilities, dtype='<f2').max())
                                           if probabilities else 0.)
                        local_evidence = (float(np.frombuffer(weights, dtype='<f2').max())
                                          if weights else 0.)
                        if edge_confidence >= permission_min_confidence and local_evidence >= edge_min_local_evidence:
                            current_perm[j] = np.frombuffer(value, dtype='<f2')
                if model.shuffle_prior_permission:
                    active = np.flatnonzero(np.linalg.norm(current_perm, axis=1) > 0)
                    if len(active) > 1:
                        current_perm[active] = current_perm[active[np.roll(np.arange(len(active)), len(active) // 2)]].copy()
                _rq4_stop('permission_prepare')
                # Current target attributes are labels only; state updates after scoring.
                target_attrs = (torch.from_numpy(np.stack([behavior_target(row[5], wv, command_context) for row in batch]))
                                if model.behavior_head is not None else None)
                with torch.set_grad_enabled(optimizer is not None):
                    losses = model(attrs[n_id], edge_index, rel, torch.from_numpy(perm), torch.from_numpy(confidence), torch.from_numpy(current_perm), local[src], local[dst], targets, history_sources, target_attrs)
                    if optimizer is not None:
                        if not accumulating:
                            optimizer.zero_grad()
                        (losses.sum() / (group_size or len(batch))).backward()
                        if update_now:
                            nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                            accumulating = False
                        else:
                            accumulating = True
                if return_conditioning and model.last_conditioning is not None:
                    conditioning_batches += 1
                    conditioning_active_batches += int(model.last_conditioning['nonzero'].any())
                    for key, value in model.last_conditioning.items(): conditioning[key].extend(value.cpu().numpy().tolist())
                values = losses.detach().numpy()
                dst_values = (model.last_runtime_losses.cpu().numpy()
                              if optimizer is None and model.last_runtime_losses is not None else values)
                total_loss += float(values.sum()); total_events += len(values)
                if optimizer is None:
                    for index, (row, loss, dst_loss) in enumerate(zip(batch, values, dst_values)):
                        if edge_callback is not None:
                            edge_callback(row, float(loss), float(dst_loss),
                                          model.last_runtime_source[index].cpu().numpy(),
                                          prior_cards[index], float(prior_q[index]))
                        if edge_records is not None:
                            edge_records.append((row[0], float(loss), float(dst_loss)))
                        for node, node_loss in ((row[1], loss), (row[2], dst_loss)):
                            total, count, first, second, third = scores.get(node, (0., 0, 0., 0., 0.))
                            if node_loss >= first:
                                first, second, third = float(node_loss), first, second
                                support_relations[node] = RELATIONS[row[3]]
                            elif node_loss >= second: second, third = float(node_loss), second
                            elif node_loss > third: third = float(node_loss)
                            scores[node] = (total + float(node_loss), count + 1, first, second, third)
                        if causal_clone_score and row[3] == RELATIONS.index('CLONE') and ':actor:' in row[2]:
                            parent_score = scores[row[1]][2]
                            total, count, first, second, third = scores[row[2]]
                            if parent_score > first:
                                scores[row[2]] = (total, count, parent_score, second, third)
                                support_relations[row[2]] = 'CLONE'
                if lineage is not None:
                    for row in batch:
                        value, probabilities = history[row[0]][1:3]
                        if value is None: raise ValueError('missing frozen A annotation for lineage context')
                        q = float(np.frombuffer(probabilities, dtype='<f2').max()) if probabilities else 0.
                        anchor = (value, q) if q >= permission_min_confidence and any(value) else None
                        effective = lineage.observe(row[7], row[1], row[2], row[3], row[6], anchor)
                        if effective is not None and anchor is None:
                            lineage_by_edge[row[0]] = effective
                _rq4_start('permission_update')
                if model.prior_source_permission and permission_prior_source_context:
                    for row in batch:
                        owner=permission_event_actor(row[1],row[2],RELATIONS[row[3]],actor_policy)
                        value, probabilities = history[row[0]][1:3]
                        if value is None: raise ValueError('missing frozen A annotation for prior-source context')
                        q = float(np.frombuffer(probabilities, dtype='<f2').max()) if probabilities else 0.
                        if q >= permission_min_confidence and any(value):
                            prior_source_context[owner] = (row[6], row[7], np.frombuffer(value, dtype='<f2').copy())
                            if capture_candidates:
                                weight_blob=history[row[0]][3]
                                weights=np.frombuffer(weight_blob,dtype='<f2').astype(np.float32) if weight_blob else np.empty(0,dtype=np.float32)
                                prior_source_context[owner]+= (weights,)
                            if prior_card_context is not None:
                                top = history[row[0]][4]
                                top_q = float(history[row[0]][5] or 0.)
                                if top is not None and top_q > 0:
                                    prior_card_context[owner] = (row[6], row[7], np.frombuffer(top, dtype='<f2').copy(), top_q)
                        if permission_prior_clone_lineage and row[3] == RELATIONS.index('CLONE') and ':actor:' in row[2]:
                            parent = prior_source_context.get(row[1])
                            if parent is not None and parent[0] == row[6] and 0 <= row[7] - parent[1] <= 1_000_000_000:
                                prior_source_context[row[2]] = parent
                _rq4_stop('permission_update')
                # Only now reveal the just-scored edge and its endpoint attributes
                # to future predictions.
                for _, left, right, _, la, ra, *_ in batch:
                    for node, raw_attrs in ((left, la), (right, ra)):
                        if model.preserve_observed_attributes:
                            observed[node] = observed_attributes(observed.get(node), json.loads(raw_attrs))
                            raw_attrs = json.dumps(observed[node])
                        attrs[lookup[node]] = torch.from_numpy(feature(raw_attrs, wv, command_context))
                    _rq4_event_done()
                loader.insert(src, dst); encounter_ids.extend(e[0] for e in batch)
    finally: db.close()
    if total_events == 0: raise ValueError(f'empty split: {split}')
    if optimizer is None:
        scores = {node: (first if node_score_reducer == 'max' else total / count if node_score_reducer == 'mean'
                         else (first + second + third) / min(count, 3))
                  for node, (total, count, first, second, third) in scores.items()}
    summary = {'batches': conditioning_batches, 'nonzero_context_batches': conditioning_active_batches,
               'nonzero_context_batch_fraction': conditioning_active_batches / max(1, conditioning_batches),
               'nonzero_context_edge_fraction': float(np.mean(conditioning['nonzero'])) if conditioning['nonzero'] else 0.,
               'permission_state_norm': distribution(conditioning['permission_norm']),
               'gate': distribution(conditioning['gate']), 'adapter_logits_norm': distribution(conditioning['adapter_norm'])}
    result = (total_loss / total_events, scores)
    if return_conditioning: result += (summary,)
    if return_support: result += (support_relations,)
    return result
