"""Synthetic contract checks only; not RQ4 observations."""
import ast
import copy
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from matched import *
import native_node_detection as n
sys.path.append(str(ROOT/'tests'))
from test_native_node_detection import complete_runtime_fixture


class MatchedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def fixture(self,root):
        db=sqlite3.connect(root/'graph.sqlite')
        db.executescript('''CREATE TABLE runs(run TEXT,split TEXT);
            CREATE TABLE edges(id INTEGER,run TEXT,line INTEGER,ts INTEGER,src TEXT,dst TEXT,
                relation INTEGER,src_attrs TEXT,dst_attrs TEXT,context INTEGER);
            CREATE TABLE association(edge INTEGER,vector BLOB,probabilities BLOB,weights BLOB,
                top_vector BLOB,top_probability REAL); INSERT INTO runs VALUES ('r','val');''')
        for i in range(1,7):
            db.execute('INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?)',(i,'r',i,i,'r:actor:p',f'r:resource:{i}',i%4,'["actor"]','["resource"]',1))
            q=np.array([.8],dtype='<f2').tobytes();v=np.zeros(12,dtype='<f2').tobytes()
            db.execute('INSERT INTO association VALUES (?,?,?,?,?,?)',(i,v,q,q,v,.8))
        complete_runtime_fixture(db);db.commit();db.close()
        (root/'dataset_contract.json').write_text(json.dumps(dict(association_actor_policy='observed_process_v1')))

    def test_full_probe_preserves_predictions(self):
        class WV(dict):vector_size=8
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);self.fixture(root);wv=WV(actor=np.ones(8,dtype=np.float32),resource=np.zeros(8,dtype=np.float32))
            model=n.NodeDetector(8,12,hidden=8,heads=2,dropout=0.,aware=True,preserve_observed_attributes=True,prior_source_permission=True).eval().requires_grad_(False)
            text=sources(n);visits=[];meter=Meter()
            measured=compile_function(text['full_measured'],n,meter,lambda:visits.append(True))
            with torch.no_grad():
                a=n.pass_split(model,root,'val',wv,12,2,20,causal_clone_score=True,permission_prior_source_context=True)
                b=measured(model,root,'val',wv,12,2,20,causal_clone_score=True,permission_prior_source_context=True)
            self.assertEqual(a,b);self.assertEqual(len(visits),6)
            self.assertEqual(set(meter.stages),{'history_io','permission_prepare','permission_update'})

    def test_off_reads_no_association_and_preserves_zero_evidence_backbone(self):
        class WV(dict):vector_size=8
        with tempfile.TemporaryDirectory() as path:
            root=Path(path);self.fixture(root);wv=WV(actor=np.ones(8,dtype=np.float32),resource=np.zeros(8,dtype=np.float32))
            model=n.NodeDetector(8,12,hidden=8,heads=2,dropout=0.,aware=True,preserve_observed_attributes=True,prior_source_permission=True).eval().requires_grad_(False)
            original=copy.deepcopy(model.state_dict());text=sources(n)
            with torch.no_grad():expected=n.pass_split(model,root,'val',wv,12,2,20,causal_clone_score=True,permission_prior_source_context=True)
            set_mode(model,'runtime',n,text['off_forward'])
            calls=[];hook=model.prior_permission.register_forward_pre_hook(lambda *args:calls.append(True))
            connect=n.connect
            def deny_association(*args,**kwargs):
                db=connect(*args,**kwargs)
                db.set_authorizer(lambda action,arg1,arg2,*rest:sqlite3.SQLITE_DENY if action==sqlite3.SQLITE_READ and arg1=='association' else sqlite3.SQLITE_OK)
                return db
            with patch.object(n,'connect',deny_association):
                replay=compile_function(text['off_measured'],n,Meter())
                with torch.no_grad():actual=replay(model,root,'val',wv,12,2,20,causal_clone_score=True,permission_prior_source_context=False)
            hook.remove();self.assertEqual(expected,actual);self.assertEqual(calls,[])
            for key,value in original.items():self.assertTrue(torch.equal(model.state_dict()[key],value),key)

    def test_source_anchors_and_all_scripts_parse(self):
        for source in sources(n).values():ast.parse(source)
        for path in (OUT/'scripts').glob('*.py'):ast.parse(path.read_text())
        with self.assertRaises(ValueError):replace_once('xx','x','y')

    def test_progress_has_five_exact_points(self):
        values=[];tracker=Checkpoints('runtime',1,values.append,counts=(2,4,6,8,10))
        for _ in range(10):tracker.event_done()
        self.assertEqual(len(values),4);tracker.finish(1.)
        self.assertEqual([r['processed_events_count'] for r in values],[2,4,6,8,10])


if __name__=='__main__':unittest.main(verbosity=2)
