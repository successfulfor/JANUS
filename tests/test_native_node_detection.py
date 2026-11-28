"""Small runnable contract checks; synthetic fixtures are NOT experiment data."""
import json
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from native_node_detection import (CausalPermissionLineage, FrozenAssociation, NodeDetector, RELATIONS,
                                   SCHEMA, causal_batches, matched_causal_batches, completed_history, migrate, metrics, pass_split,
                                   freeze_runtime_backbone, node_type, observed_attributes, permission_context, prediction, risk_type, snapshot_schedule, tokens,
                                   relation_balance, type_conditioned_threshold, validate_materialized_graph,
                                   validation_threshold)


def complete_runtime_fixture(db):
    # Keep synthetic fixtures on the production read schema, not legacy exports.
    for table, fields in {
        'edges': {'context': 'INTEGER DEFAULT 1', 'dynamic': "TEXT DEFAULT '{}'"},
        'association': {'probabilities': 'BLOB', 'weights': 'BLOB',
                        'top_vector': 'BLOB', 'top_probability': 'REAL'},
    }.items():
        columns = {row[1] for row in db.execute(f'PRAGMA table_info({table})')}
        for field, declaration in fields.items():
            if field not in columns:
                db.execute(f'ALTER TABLE {table} ADD COLUMN {field} {declaration}')


class NativeNodeContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_recorded_A_command_view_uses_observed_endpoint_without_mutation(self):
        from native_node_detection import association_event_view
        dynamic={'process_family':'kubectl','ts_ns':123,'semantic_terms':['api_client','cmd_resource=nodes']}
        src=['actor','kubectl','/bin/kubectl','get secrets']
        dst=['actor','kubectl','/bin/kubectl','get pods']
        self.assertIs(association_event_view(dynamic,src,dst,'CLONE','stored_v1'),dynamic)
        clone=association_event_view(dynamic,src,dst,'CLONE','recorded_command_v1')
        opened=association_event_view(dynamic,src,dst,'OPEN','recorded_command_v1')
        self.assertIn('cmd_resource=pods',clone['semantic_terms'])
        self.assertIn('cmd_resource=secrets',opened['semantic_terms'])
        self.assertEqual(clone['ts_ns'],123)
        self.assertEqual(dynamic['semantic_terms'],['api_client','cmd_resource=nodes'])
        with self.assertRaisesRegex(ValueError,'unknown'):
            association_event_view(dynamic,src,dst,'OPEN','invalid')

    def test_wrong_actor_policy_refuses_annotation_before_any_cache_write(self):
        from native_node_detection import annotate
        with patch('native_node_detection.validate', return_value={}), \
             patch('native_node_detection.FrozenAssociation') as association, \
             patch('native_node_detection.connect') as connect:
            association.return_value.actor_policy = 'observed_process_v1'
            with self.assertRaisesRegex(ValueError, 'differs from trained A'):
                annotate(Path('/not-used'), Path('/not-used'))
            connect.assert_not_called()

    def test_changed_A_command_view_refuses_old_cache_before_annotation(self):
        from native_node_detection import annotate
        with tempfile.TemporaryDirectory() as tmp:
            dataset=Path(tmp)
            (dataset/'dataset_contract.json').write_text(json.dumps({
                'association_prefix':'causal_resource_anchor_v1',
                'association_actor_policy':'observed_process_v1',
                'association_observability_gate':True}))
            with patch('native_node_detection.validate',return_value={}), \
                 patch('native_node_detection.FrozenAssociation') as association, \
                 patch('native_node_detection.connect') as connect, \
                 patch('native_node_detection.extend_association_cache') as extend:
                association.return_value.actor_policy='observed_process_v1'
                connect.return_value.execute.return_value.fetchone.return_value=(1,)
                with self.assertRaisesRegex(ValueError,'input view'):
                    annotate(dataset,Path('/not-used'),require_resource_evidence=True,
                             actor_policy='observed_process_v1',command_view='recorded_command_v1')
                extend.assert_not_called()

    def test_causal_target_head_cannot_read_current_destination_embedding(self):
        model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0,
                             causal_target_prediction=True)
        source = torch.randn(2, 8)
        label = torch.randn(2, 8)
        relations = torch.tensor([RELATIONS.index('OPEN'), RELATIONS.index('CONNECT')])
        loss_a = model.add_behavior_loss(torch.zeros(2), source, torch.randn(2, 8), label, relations)
        loss_b = model.add_behavior_loss(torch.zeros(2), source, torch.randn(2, 8), label, relations)
        torch.testing.assert_close(loss_a, loss_b)

    def test_frozen_runtime_keeps_backbone_and_trains_only_source_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'runtime_only.pt'
            baseline = NodeDetector(8, 12, hidden=8, heads=2, dropout=0)
            torch.save(baseline.state_dict(), checkpoint)
            treatment = NodeDetector(8, 12, hidden=8, heads=2, dropout=0,
                                     aware=True, permission_source_only=True)
            freeze_runtime_backbone(treatment, checkpoint)
            torch.testing.assert_close(treatment.src_linear.weight, baseline.src_linear.weight)
            self.assertFalse(any(p.requires_grad for p in treatment.encoder.parameters()))
            self.assertTrue(all(p.requires_grad for p in treatment.permission.parameters()))
            self.assertTrue(all(p.requires_grad for p in treatment.gate.parameters()))

    def test_frozen_prior_source_is_runtime_identical_without_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'runtime_only.pt'
            baseline = NodeDetector(8, 12, hidden=8, heads=2, dropout=0)
            torch.save(baseline.state_dict(), checkpoint)
            treatment = NodeDetector(8, 12, hidden=8, heads=2, dropout=0,
                                     aware=True, prior_source_permission=True,
                                     prior_source_owned_scores=True)
            freeze_runtime_backbone(treatment, checkpoint)
            self.assertFalse(any(p.requires_grad for p in treatment.encoder.parameters()))
            self.assertTrue(all(p.requires_grad for p in treatment.prior_permission.parameters()))
            self.assertTrue(all(p.requires_grad for p in treatment.prior_gate.parameters()))
            baseline.eval(); treatment.eval()
            attrs = torch.randn(3, 8)
            history = torch.tensor([[0, 1], [1, 2]])
            relations = torch.tensor([0, 1])
            endpoints = torch.tensor([0, 1])
            with torch.no_grad():
                expected = baseline(attrs, history, relations, torch.zeros(2, 12),
                                    torch.zeros(2), torch.zeros(2, 12), endpoints,
                                    endpoints + 1, relations)
                actual = treatment(attrs, history, relations, torch.zeros(2, 12),
                                   torch.zeros(2), torch.zeros(2, 12), endpoints,
                                   endpoints + 1, relations)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(treatment.last_runtime_losses, expected)

    def test_clone_score_inherits_only_observed_parent_score(self):
        class WV(dict): vector_size = 8

        class FixedLoss(torch.nn.Module):
            permission = history_edge_projection = history_attention_bias = history_message_film = behavior_head = None
            edge_conditioned_permission = prior_source_permission = preserve_observed_attributes = shuffle_prior_permission = False
            permission_source_only = False
            last_runtime_losses = None

            def forward(self, *args):
                target = args[8]
                return torch.where(target == RELATIONS.index('OPEN'), 3., .2)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('''CREATE TABLE runs(run TEXT,split TEXT);
                CREATE TABLE edges(id INTEGER,run TEXT,line INTEGER,ts INTEGER,src TEXT,dst TEXT,
                    relation INTEGER,src_attrs TEXT,dst_attrs TEXT,context INTEGER);
                CREATE TABLE association(edge INTEGER,vector BLOB,probabilities BLOB,weights BLOB,
                    top_vector BLOB,top_probability REAL);
                INSERT INTO runs VALUES ('r','val');''')
            db.executemany('INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?)', [
                (1, 'r', 1, 1, 'r:actor:parent', 'r:resource:file', RELATIONS.index('OPEN'),
                 '["actor"]', '["resource"]', 1),
                (2, 'r', 2, 2, 'r:actor:parent', 'r:actor:child', RELATIONS.index('CLONE'),
                 '["actor"]', '["actor"]', 1)])
            complete_runtime_fixture(db)
            db.commit(); db.close()
            model = FixedLoss()
            _, normal = pass_split(model, root, 'val', WV(), 12, 1, 20)
            _, inherited = pass_split(model, root, 'val', WV(), 12, 1, 20,
                                      causal_clone_score=True)
            self.assertAlmostEqual(normal['r:actor:child'], .2)
            self.assertAlmostEqual(inherited['r:actor:child'], 3.)

    def test_lineage_context_is_causal_snapshot_bounded_and_parent_to_child(self):
        lineage = CausalPermissionLineage(ttl_ns=10)
        anchor = (b'permission', .8)
        clone = RELATIONS.index('CLONE'); opened = RELATIONS.index('OPEN')
        self.assertIsNone(lineage.observe(0, 'r:actor:p', 'r:actor:c', clone, 1, None))
        self.assertEqual(lineage.observe(1, 'r:actor:p', 'r:resource:f', opened, 1, anchor), anchor)
        self.assertEqual(lineage.observe(2, 'r:actor:p', 'r:actor:c', clone, 1, None), anchor)
        self.assertEqual(lineage.observe(3, 'r:actor:c', 'r:resource:f', opened, 1, None), anchor)
        self.assertIsNone(lineage.observe(4, 'r:actor:c', 'r:resource:f', opened, 2, None))
        self.assertIsNone(lineage.observe(12, 'r:actor:p', 'r:resource:f', opened, 1, None))

    def test_lineage_context_reaches_historical_clone_without_changing_a_cache(self):
        class WV(dict): vector_size = 8
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('''CREATE TABLE runs(run TEXT,split TEXT);
                CREATE TABLE edges(id INTEGER,run TEXT,line INTEGER,ts INTEGER,src TEXT,dst TEXT,
                    relation INTEGER,src_attrs TEXT,dst_attrs TEXT,context INTEGER);
                CREATE TABLE association(edge INTEGER,vector BLOB,probabilities BLOB,weights BLOB,
                    top_vector BLOB,top_probability REAL); INSERT INTO runs VALUES ('r','val');''')
            edges = [(1, 'r:actor:p', 'r:resource:f', RELATIONS.index('OPEN')),
                     (2, 'r:actor:p', 'r:actor:c', RELATIONS.index('CLONE')),
                     (3, 'r:actor:c', 'r:resource:g', RELATIONS.index('OPEN'))]
            for i, src, dst, relation in edges:
                db.execute('INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?)',
                           (i, 'r', i, i, src, dst, relation, '["actor"]', '["actor"]', 1))
                vector = np.full(12, 1 if i == 1 else 0, dtype='<f2').tobytes()
                probability = np.array([.9 if i == 1 else 0], dtype='<f2').tobytes()
                db.execute('INSERT INTO association VALUES (?,?,?,?,?,?)',
                           (i, vector, probability, probability, None, None))
            complete_runtime_fixture(db)
            db.commit(); db.close()
            wv = WV({'actor': np.ones(8, dtype=np.float32)})
            model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True,
                                 permission_source_only=True)
            seen = []
            def record(_, args):
                if len(args[2]):
                    seen.extend(float(value.abs().sum()) for rel, value in zip(args[2], args[3])
                                if int(rel) == RELATIONS.index('CLONE'))
            hook = model.register_forward_pre_hook(record)
            pass_split(model, root, 'val', wv, 12, 1, 20, permission_lineage_context=True)
            hook.remove()
            self.assertTrue(any(value > 0 for value in seen))
            db = sqlite3.connect(root / 'graph.sqlite')
            self.assertFalse(any(db.execute('SELECT vector FROM association WHERE edge=2').fetchone()[0]))
            db.close()

    def test_prior_source_context_is_previous_batch_only_and_expires(self):
        class WV(dict): vector_size = 8
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('''CREATE TABLE runs(run TEXT,split TEXT);
                CREATE TABLE edges(id INTEGER,run TEXT,line INTEGER,ts INTEGER,src TEXT,dst TEXT,
                    relation INTEGER,src_attrs TEXT,dst_attrs TEXT,context INTEGER);
                CREATE TABLE association(edge INTEGER,vector BLOB,probabilities BLOB,weights BLOB,
                    top_vector BLOB,top_probability REAL); INSERT INTO runs VALUES ('r','val');''')
            for i, ts, snapshot in ((1, 1, 1), (2, 2, 1), (3, 3, 1),
                                    (4, 2_000_000_010, 1), (5, 2_000_000_011, 2)):
                db.execute('INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?)',
                           (i, 'r', i, ts, 'r:actor:p', f'r:resource:f{i}', RELATIONS.index('OPEN'),
                            '["actor"]', '["resource"]', snapshot))
                vector = np.full(12, 1 if i == 1 else 0, dtype='<f2').tobytes()
                probability = np.array([.9 if i == 1 else 0], dtype='<f2').tobytes()
                db.execute('INSERT INTO association VALUES (?,?,?,?,?,?)',
                           (i, vector, probability, probability, None, None))
            complete_runtime_fixture(db)
            db.commit(); db.close()
            model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True,
                                 prior_source_permission=True)
            seen = []
            hook = model.register_forward_pre_hook(
                lambda _, args: seen.extend(float(value.abs().sum()) for value in args[5]))
            pass_split(model, root, 'val', WV({'actor': np.ones(8, dtype=np.float32)}), 12, 2, 20,
                       permission_prior_source_context=True)
            hook.remove()
            self.assertEqual(seen[:2], [0., 0.])
            self.assertGreater(seen[2], 0.)
            self.assertEqual(seen[3:], [0., 0.])
            seen.clear()
            hook = model.register_forward_pre_hook(
                lambda _, args: seen.extend(float(value.abs().sum()) for value in args[5]))
            pass_split(model, root, 'val', WV({'actor': np.ones(8, dtype=np.float32)}), 12, 2, 20,
                       permission_prior_source_context=True, admitted_edges=frozenset())
            hook.remove()
            self.assertEqual(seen, [0.] * 5)
            seen.clear()
            hook = model.register_forward_pre_hook(
                lambda _, args: seen.extend(float(value.abs().sum()) for value in args[5]))
            pass_split(model, root, 'val', WV({'actor': np.ones(8, dtype=np.float32)}), 12, 2, 20,
                       permission_prior_source_context=True, same_batch_permission_context=True)
            hook.remove()
            self.assertEqual(seen[0], 0.)
            self.assertGreater(seen[1], 0.)
            self.assertGreater(seen[2], 0.)
            self.assertEqual(seen[3:], [0., 0.])

    def test_prior_clone_lineage_reaches_child_only_after_clone_is_scored(self):
        class WV(dict): vector_size = 8
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('''CREATE TABLE runs(run TEXT,split TEXT);
                CREATE TABLE edges(id INTEGER,run TEXT,line INTEGER,ts INTEGER,src TEXT,dst TEXT,
                    relation INTEGER,src_attrs TEXT,dst_attrs TEXT,context INTEGER);
                CREATE TABLE association(edge INTEGER,vector BLOB,probabilities BLOB,weights BLOB,
                    top_vector BLOB,top_probability REAL); INSERT INTO runs VALUES ('r','val');''')
            for i, src, dst, relation in ((1, 'r:actor:p', 'r:actor:c', 'CLONE'),
                                          (2, 'r:actor:p', 'r:resource:f', 'OPEN'),
                                          (3, 'r:actor:c', 'r:resource:g', 'OPEN')):
                db.execute('INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?)',
                           (i, 'r', i, i, src, dst, RELATIONS.index(relation), '["actor"]', '["resource"]', 1))
                vector = np.full(12, 1 if i == 1 else 0, dtype='<f2').tobytes()
                q = np.array([.9 if i == 1 else 0], dtype='<f2').tobytes()
                db.execute('INSERT INTO association VALUES (?,?,?,?,?,?)', (i, vector, q, q, None, None))
            complete_runtime_fixture(db)
            db.commit(); db.close()
            model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True,
                                 prior_source_permission=True)
            seen = []
            hook = model.register_forward_pre_hook(
                lambda _, args: seen.extend(float(value.abs().sum()) for value in args[5]))
            pass_split(model, root, 'val', WV({'actor': np.ones(8, dtype=np.float32)}), 12, 2, 20,
                       permission_prior_source_context=True, permission_prior_clone_lineage=True)
            hook.remove()
            self.assertEqual(seen[:2], [0., 0.])
            self.assertGreater(seen[2], 0.)
            seen.clear()
            hook = model.register_forward_pre_hook(
                lambda _, args: seen.extend(float(value.abs().sum()) for value in args[5]))
            pass_split(model, root, 'val', WV({'actor': np.ones(8, dtype=np.float32)}), 12, 3, 20,
                       permission_prior_source_context=True, same_batch_permission_context=True)
            hook.remove()
            self.assertEqual(seen[2], 0.)
            seen.clear()
            hook = model.register_forward_pre_hook(
                lambda _, args: seen.extend(float(value.abs().sum()) for value in args[5]))
            pass_split(model, root, 'val', WV({'actor': np.ones(8, dtype=np.float32)}), 12, 3, 20,
                       permission_prior_source_context=True, permission_prior_clone_lineage=True,
                       same_batch_permission_context=True)
            hook.remove()
            self.assertEqual(seen[0], 0.)
            self.assertGreater(seen[2], 0.)

    def test_observed_process_permission_reaches_child_after_scoring_not_parent(self):
        class WV(dict): vector_size = 8
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'dataset_contract.json').write_text(json.dumps(
                {'association_actor_policy': 'observed_process_v1'}))
            db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('''CREATE TABLE runs(run TEXT,split TEXT);
                CREATE TABLE edges(id INTEGER,run TEXT,line INTEGER,ts INTEGER,src TEXT,dst TEXT,
                    relation INTEGER,src_attrs TEXT,dst_attrs TEXT,context INTEGER,dynamic TEXT);
                CREATE TABLE association(edge INTEGER,vector BLOB,probabilities BLOB,weights BLOB,
                    top_vector BLOB,top_probability REAL); INSERT INTO runs VALUES ('r','val');''')
            events = [(1, 1, 'r:actor:p', 'r:actor:c', 'CLONE', 1),
                      (2, 2, 'r:actor:p', 'r:resource:f', 'OPEN', 1),
                      (3, 3, 'r:actor:c', 'r:resource:g', 'OPEN', 1),
                      (4, 2_000_000_010, 'r:actor:c', 'r:resource:h', 'OPEN', 1),
                      (5, 2_000_000_011, 'r:actor:c', 'r:resource:i', 'OPEN', 2)]
            for i, ts, src, dst, relation, context in events:
                db.execute('INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                           (i, 'r', i, ts, src, dst, RELATIONS.index(relation),
                            '["actor"]', '["resource"]', context, '{}'))
                vector = np.full(12, int(i == 1), dtype='<f2').tobytes()
                q = np.array([.9 if i == 1 else 0], dtype='<f2').tobytes()
                db.execute('INSERT INTO association VALUES (?,?,?,?,?,?)',
                           (i, vector, q, q, None, None))
            db.commit(); db.close()
            model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True,
                                 prior_source_permission=True)
            seen = []
            hook = model.register_forward_pre_hook(
                lambda _, args: seen.extend(float(value.abs().sum()) for value in args[5]))
            try:
                pass_split(model, root, 'val', WV({'actor': np.ones(8, dtype=np.float32)}),
                           12, 1, 20, permission_prior_source_context=True)
            finally:
                hook.remove()
            self.assertEqual(seen[:2], [0., 0.])
            self.assertGreater(seen[2], 0.)
            self.assertEqual(seen[3:], [0., 0.])
            with self.assertRaisesRegex(ValueError, 'isolated prior-source'):
                pass_split(model, root, 'val', WV(), 12, 1, 20,
                           permission_prior_source_context=True, same_batch_permission_context=True)
            (root / 'dataset_contract.json').unlink()
            seen.clear()
            hook = model.register_forward_pre_hook(
                lambda _, args: seen.extend(float(value.abs().sum()) for value in args[5]))
            try:
                pass_split(model, root, 'val', WV({'actor': np.ones(8, dtype=np.float32)}),
                           12, 1, 20, permission_prior_source_context=True)
            finally:
                hook.remove()
            self.assertEqual(seen[0], 0.)
            self.assertGreater(seen[1], 0.)
            self.assertEqual(seen[2:], [0., 0., 0.])

    def test_prior_source_owned_scoring_keeps_runtime_loss_for_target(self):
        torch.manual_seed(7)
        model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True,
                             prior_source_permission=True, prior_source_owned_scores=True)
        model.eval()
        with torch.no_grad():
            model.prior_permission.weight.fill_(.5)
        x = torch.randn(3, 8)
        edges = torch.tensor([[0, 1], [1, 2]])
        rel = torch.tensor([0, 1])
        src, dst = torch.tensor([0, 1]), torch.tensor([1, 2])
        with torch.no_grad():
            conditioned = model(x, edges, rel, torch.zeros(2, 12), torch.zeros(2),
                                torch.ones(2, 12), src, dst, rel)
            runtime = model(x, edges, rel, torch.zeros(2, 12), torch.zeros(2),
                            torch.zeros(2, 12), src, dst, rel)
        torch.testing.assert_close(model.last_runtime_losses, runtime)
        self.assertFalse(torch.allclose(conditioned, runtime))

    def test_prior_permission_residual_is_bounded_by_runtime_state(self):
        class PassThrough(torch.nn.Module):
            def forward(self, x, *_): return x

        torch.manual_seed(4)
        capped = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True,
                              prior_source_permission=True, permission_residual_cap_ratio=.02)
        uncapped = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True,
                                prior_source_permission=True)
        uncapped.load_state_dict(capped.state_dict())
        for model in (capped, uncapped):
            model.encoder = PassThrough()
            with torch.no_grad():
                model.prior_permission.weight.fill_(1.)
                model.prior_gate.weight.zero_()
                model.prior_gate.bias.zero_()
        x = torch.randn(3, 8)
        edges = torch.tensor([[0, 1], [1, 2]])
        rel = torch.tensor([0, 1])
        src, dst = torch.tensor([0, 1]), torch.tensor([1, 2])
        current = torch.ones(2, 12) * 100
        seen = {}
        for name, model in (('capped', capped), ('uncapped', uncapped)):
            hook = model.decoder.register_forward_pre_hook(
                lambda _, args, key=name: seen.update({key: args[0].detach().clone()}))
            model(x, edges, rel, torch.zeros(2, 12), torch.zeros(2), current,
                  src, dst, rel)
            hook.remove()
        runtime = capped.src_linear(x) + capped.dst_linear(x)
        ratio = (seen['capped'] - runtime[src]).norm(dim=-1) / runtime[src].norm(dim=-1)
        self.assertTrue(bool((ratio <= .020001).all()))
        uncapped_ratio = (seen['uncapped'] - runtime[src]).norm(dim=-1) / runtime[src].norm(dim=-1)
        self.assertTrue(bool((uncapped_ratio > .02).all()))

    def test_zero_residual_matches_official_layers_and_full_backbone_trains(self):
        torch.manual_seed(2); base = NodeDetector(8, 12, hidden=8, heads=2, dropout=0)
        aware = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True)
        aware.load_state_dict(base.state_dict(), strict=False)
        x = torch.randn(3, 8); index = torch.tensor([[0, 1], [1, 2]])
        rel = torch.tensor([0, 1]); perm = torch.randn(2, 12)
        src, dst, targets = torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([2, 3])
        expected = base(x, index, rel, perm, torch.ones(2), torch.zeros(2, 12), src, dst, targets)
        actual = aware(x, index, rel, perm, torch.ones(2), torch.zeros(2, 12), src, dst, targets)
        torch.testing.assert_close(expected, actual)
        actual.mean().backward()
        self.assertGreater(aware.permission.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.requires_grad for p in aware.parameters()))
        self.assertIsNotNone(aware.encoder.conv.lin_query.weight.grad)

    def test_multiple_candidates_use_card_specific_event_attention(self):
        model = object.__new__(FrozenAssociation)
        model.state = {'evidence_scale': 2., 'evidence_bias': -1.}
        model.score = {'temperature': .12, 'evidence_scale': 2., 'evidence_bias': -1.}
        model.event_selector = None
        model.dim = 3
        z = torch.eye(3); units = torch.tensor([[[1., 0., 0.], [1., 0., 0.]],
                                                [[0., 1., 0.], [0., 1., 0.]],
                                                [[0., 0., 1.], [0., 0., 1.]]])
        states = torch.tensor([[2., 0., 0.], [0., 2., 0.]])
        value, q, weight, support, top, top_q = model.edge_evidence(z, units, torch.ones(3), states, torch.tensor([True, True]), 2)
        self.assertEqual(q.shape, weight.shape)
        self.assertFalse(torch.allclose(weight[0:1], weight[1:2]))
        torch.testing.assert_close(value, (weight[:, None] * z).sum(0))
        torch.testing.assert_close(top, z[weight.argmax()])
        self.assertAlmostEqual(top_q, float(q[weight.argmax()]))
        self.assertGreater(support, .5)
        value, q, weight, support, top, top_q = model.edge_evidence(torch.empty(0, 3), torch.empty(0, 6, 3), torch.ones(3), states, torch.tensor([True, True]), 2)
        torch.testing.assert_close(value, torch.zeros(3)); self.assertEqual(len(q), 0); self.assertEqual(len(weight), 0); self.assertEqual(support, 0.)

    def test_snapshot_schedule_uses_capture_time_not_label_or_script_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); before = root / 'before.json'; after = root / 'after.json'
            before.write_text('{}'); after.write_text('{}')
            record = {'start_ts_ns': 10, 'end_ts_ns': 20, 'label': 'malicious',
                      'before_rbac': str(before), 'before_pods': str(before),
                      'after_rbac': str(after), 'after_pods': str(after)}
            manifest = root / 'state_transition_manifest.jsonl'
            manifest.write_text(json.dumps(record) + '\n')
            first = snapshot_schedule(root)
            record['label'] = 'benign'; manifest.write_text(json.dumps(record) + '\n')
            self.assertEqual(first, snapshot_schedule(root))
            self.assertEqual(len(first), 2)
            self.assertGreater(first[0][0], 20)
            self.assertGreaterEqual(first[-1][0], after.stat().st_mtime_ns)

    def test_relation_loss_and_node_aggregation_use_previous_batch_only(self):
        class WV(dict): vector_size = 8
        wv = WV({'actor': np.ones(8, dtype=np.float32)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('''CREATE TABLE runs(run TEXT,split TEXT);
                CREATE TABLE edges(id INTEGER,run TEXT,line INTEGER,ts INTEGER,src TEXT,dst TEXT,
                relation INTEGER,src_attrs TEXT,dst_attrs TEXT);
                CREATE TABLE association(edge INTEGER,vector BLOB); INSERT INTO runs VALUES ('r','train');''')
            for i in range(4):
                db.execute('INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?)', (i, 'r', i, i, 'p', f'f{i}', i, '["actor"]', '["file"]'))
                db.execute('INSERT INTO association VALUES (?,?)', (i, np.ones(12, dtype='<f2').tobytes()))
            complete_runtime_fixture(db)
            db.commit(); db.close()
            model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True)
            seen, seen_attrs = [], []
            def record(_, args):
                seen.append(args[2].tolist())
                seen_attrs.append(args[0].detach().clone())
            hook = model.register_forward_pre_hook(record)
            loss, scores = pass_split(model, root, 'train', wv, 12, 2, 20)
            hook.remove()
            self.assertEqual(seen[0], [])
            self.assertTrue(torch.equal(seen_attrs[0], torch.zeros_like(seen_attrs[0])))
            self.assertTrue(set(seen[1]).issubset({0, 1}))
            self.assertEqual(len(scores), 5)
            self.assertEqual(scores['p'], max(scores[f'f{i}'] for i in range(4)))
            _, mean_scores = pass_split(model, root, 'train', wv, 12, 2, 20, node_score_reducer='mean')
            self.assertLessEqual(mean_scores['p'], scores['p'])
            _, top3_scores = pass_split(model, root, 'train', wv, 12, 2, 20, node_score_reducer='top3')
            self.assertGreaterEqual(top3_scores['p'], mean_scores['p'])
            self.assertLessEqual(top3_scores['p'], scores['p'])
            self.assertTrue(np.isfinite(loss))
            optimizer = torch.optim.Adam(model.parameters())
            pass_split(model, root, 'train', wv, 12, 2, 20, optimizer)

    def test_label_free_risk_and_mcc(self):
        card = {'operation': {'verb': 'create', 'resource': 'pods', 'subresource': 'exec'}}
        self.assertEqual(risk_type(card), 'pod_exec')
        self.assertEqual(metrics([0, 1], [0., 1.], .5)['mcc'], 1.)
        thresholds = type_conditioned_threshold({'r:actor:x': 2., 'r:resource:y': 1.}, .5)
        self.assertEqual(node_type('r:actor:x'), 'actor')
        self.assertTrue(prediction(2.1, 'r:actor:x', thresholds))
        self.assertEqual(validation_threshold({'a': 0., 'b': 1., 'c': 2., 'd': 3.}, .75), 3.)
        self.assertNotIn('malicious_ground_truth_v2', ' '.join(tokens(['malicious_ground_truth_v2/4_10.sh'])))
        self.assertEqual(tokens(['malicious_ground_truth/4_10.sh']), tokens(['benign_ground_truth/4_10.sh']))
        self.assertEqual(tokens(['malicious_ground_truth_v2/4_10.sh']), tokens(['benign_ground_truth/4_10.sh']))

    def test_exec_boundary_reveals_only_prior_command(self):
        rows = [(0, 'a', 'x', 0), (1, 'a', 'x', 1), (2, 'b', 'y', 2),
                (3, 'a', 'z', 3), (4, 'c', 'q', 2)]
        self.assertEqual([[row[0] for row in batch] for batch in causal_batches(rows, 4)],
                         [[0, 1, 2], [3, 4]])
        command = tokens(['actor', 'kubectl', 'kubectl', '-n.kubernetes-dashboard.create.token.'], True)
        self.assertIn('create', command)
        self.assertIn('token', command)
        self.assertNotIn('create', tokens(['actor', 'kubectl', 'kubectl', '-n.kubernetes-dashboard.create.token.']))
        self.assertEqual(tokens(['net_target', '127.0.0.1:443']), ['net_target', '127.0.0.1', '443'])

    def test_matched_causal_batches_keep_fixed_optimizer_groups(self):
        rows = [(0, 'a', 'x', 0), (1, 'a', 'x', 1), (2, 'b', 'y', 2),
                (3, 'a', 'z', 3), (4, 'c', 'q', 2), (5, 'd', 'q', 0)]
        self.assertEqual([([row[0] for row in part], total, last)
                          for part, total, last in matched_causal_batches(rows, 4)],
                         [([0, 1, 2], 4, False), ([3], 4, True), ([4, 5], 2, True)])

    def test_relation_balance_uses_benign_training_frequency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('CREATE TABLE runs(run TEXT,split TEXT); CREATE TABLE edges(relation INTEGER,run TEXT); INSERT INTO runs VALUES ("r","train");')
            db.executemany('INSERT INTO edges VALUES (?,"r")', [(0,)] * 1 + [(1,)] * 4 + [(2,)] * 16 + [(3,)] * 4)
            db.commit(); db.close()
            weights = relation_balance(root)
            self.assertGreater(weights[0], weights[2])
            self.assertAlmostEqual(weights.mean().item(), 1.)

    def test_partial_attributes_preserve_past_only_and_reset_on_exec_change(self):
        previous = ['actor', 'kubectl', '/bin/kubectl', 'get pods']
        self.assertEqual(observed_attributes(previous, ['actor', 'parent']), previous)
        self.assertEqual(observed_attributes(previous, ['actor', 'kubectl', '', '']), previous)
        changed = ['actor', 'sh', '/bin/sh', '']
        self.assertEqual(observed_attributes(previous, changed), changed)
        changed = ['actor', 'kubectl', '/tmp/kubectl', '']
        self.assertEqual(observed_attributes(previous, changed), changed)
        class WV(dict): vector_size = 8
        wv = WV({'actor': np.ones(8, dtype=np.float32), 'kubectl': np.full(8, 2., dtype=np.float32)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('''CREATE TABLE runs(run TEXT,split TEXT);
                CREATE TABLE edges(id INTEGER,run TEXT,line INTEGER,ts INTEGER,src TEXT,dst TEXT,
                relation INTEGER,src_attrs TEXT,dst_attrs TEXT);
                CREATE TABLE association(edge INTEGER,vector BLOB); INSERT INTO runs VALUES ('r','train');''')
            for i, attrs in enumerate([previous, ['actor', 'parent'], ['actor', 'sh', '/bin/sh', '']]):
                db.execute('INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?)',
                           (i, 'r', i, i, 'p', 'f', 2, json.dumps(attrs), '["resource","f"]'))
            complete_runtime_fixture(db)
            db.commit(); db.close()
            model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, preserve_observed_attributes=True)
            seen = []
            hook = model.register_forward_pre_hook(lambda _, args: seen.append(args[0][args[6][0]].clone()))
            pass_split(model, root, 'train', wv, 12, 1, 20)
            hook.remove()
            self.assertEqual(seen[0].abs().sum().item(), 0)
            self.assertGreater(seen[1].abs().sum().item(), 0)
            torch.testing.assert_close(seen[1], seen[2])

    def test_permission_context_stays_on_history_source(self):
        # Neighbor-loader directions do not identify the original event source.
        edges = torch.tensor([[2, 3], [0, 1]])
        residual = torch.tensor([[1., 2.], [3., 4.]])
        source_only = permission_context(4, edges, residual, True, history_sources=torch.tensor([0, 1]))
        torch.testing.assert_close(source_only, torch.tensor([[1., 2.], [3., 4.], [0., 0.], [0., 0.]]))
        empty = permission_context(4, edges[:, :0], residual[:0], True,
                                   history_sources=torch.tensor([], dtype=torch.long))
        torch.testing.assert_close(empty, torch.zeros(4, 2))
        all_endpoints = permission_context(4, edges, residual, False)
        torch.testing.assert_close(all_endpoints, torch.tensor([[1., 2.], [3., 4.], [1., 2.], [3., 4.]]))
        endpoint_specific = permission_context(4, edges, residual, False, residual * 10)
        torch.testing.assert_close(endpoint_specific, torch.tensor([[10., 20.], [30., 40.], [1., 2.], [3., 4.]]))

    def test_endpoint_specific_permission_learns_both_endpoint_projections(self):
        model = NodeDetector(8, 12, hidden=8, heads=2, dropout=0, aware=True, endpoint_specific_permission=True)
        x = torch.randn(3, 8); index = torch.tensor([[0, 1], [1, 2]])
        out = model(x, index, torch.tensor([0, 1]), torch.randn(2, 12), torch.ones(2),
                    torch.zeros(2, 12), torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([2, 3]))
        out.mean().backward()
        self.assertGreater(model.permission.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.target_permission.weight.grad.abs().sum().item(), 0)

    def test_completed_history_requires_checkpoint_and_every_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); history = [{'epoch': 1}, {'epoch': 2}]
            (root / 'runtime_only_history.json').write_text(json.dumps(history))
            self.assertIsNone(completed_history(root, 'runtime_only', 2))
            (root / 'runtime_only.pt').touch()
            self.assertEqual(completed_history(root, 'runtime_only', 2), history)
            self.assertIsNone(completed_history(root, 'runtime_only', 3))

    def test_missing_raw_sources_require_a_complete_materialized_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); db = sqlite3.connect(root / 'graph.sqlite')
            db.executescript('''CREATE TABLE runs(run TEXT, split TEXT, events INTEGER);
                CREATE TABLE edges(id INTEGER, context INTEGER);''')
            db.execute("INSERT INTO runs VALUES ('r','train',4)")
            db.executemany('INSERT INTO edges VALUES (?,1)', [(i,) for i in range(4)])
            db.commit(); db.close()
            contract = {'raw_sources': [{'path': str(root / 'gone.json'), 'size': 1, 'mtime_ns': 1}],
                        'counts': {'raw_events': 5, 'unmapped_events': 1, 'events_without_observed_snapshot': 0}}
            self.assertEqual(validate_materialized_graph(root, contract),
                             'materialized_graph_verified_raw_sources_unavailable')

    def test_migration_preserves_old_cache_and_starts_card_attention_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'dataset_contract.json').write_text(json.dumps({'schema': 'historical-orthrus-node-v1', 'source_root': str(__import__('native_node_detection').SOURCE)}))
            db = sqlite3.connect(root / 'graph.sqlite')
            db.execute('CREATE TABLE association (edge INTEGER PRIMARY KEY, vector BLOB, probabilities BLOB, support REAL)')
            db.execute('INSERT INTO association VALUES (1,?,?,?)', (b'v', b'q', .5)); db.commit(); db.close()
            self.assertEqual(migrate(root)['status'], 'migrated')
            db = sqlite3.connect(root / 'graph.sqlite')
            self.assertEqual(db.execute('SELECT count(*) FROM association_global_only_v1').fetchone()[0], 1)
            self.assertEqual(db.execute('SELECT count(*) FROM association').fetchone()[0], 0)
            self.assertIn('weights', [row[1] for row in db.execute('PRAGMA table_info(association)')]); db.close()
            self.assertEqual(json.loads((root / 'dataset_contract.json').read_text())['schema'], SCHEMA)


if __name__ == '__main__': unittest.main()
