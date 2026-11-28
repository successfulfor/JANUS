"""Single-component deletions from the observed-A best full reference."""
import argparse
import json
import math
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import run_permission_component_ablation as common
from causal_permission_prefix import CausalPermissionPrefix, permission_event_actor
from train_association import rows

native = common.native
ROOT = native.ROOT
NAME = 'component_ablation_best_single_v1'
OUT = ROOT / 'results/full_experiment' / NAME
DATA = ROOT / 'data' / NAME


def configure():
    common.configure_reference('observed_best_v1')
    common.OUT, common.DATA = OUT, DATA


def no_augmentation_data(source, target):
    if target.exists(): raise ValueError(f'refusing existing pairs: {target}')
    caps = list(rows(source / 'capabilities.jsonl'))
    episodes = list(rows(source / 'episodes.jsonl'))
    pairs = list(rows(source / 'pairs.jsonl'))
    full_caps = {r['capability_id'] for r in caps if r['split'] == 'train'}
    full_eps = {r['episode_id'] for r in episodes if r['split'] == 'train' and r.get('sysdig_support')}
    training_families = {r['scenario'] for r in episodes if r['split'] == 'train' and r.get('scenario')}
    positives = {(r['capability_id'], r['episode_id']) for r in pairs
                 if r['label'] and r['capability_id'] in full_caps and r['episode_id'] in full_eps}
    caps = [r for r in caps if r['split'] != 'train' or r['capability_id'].endswith(':base')]
    episodes = [r for r in episodes if r['split'] != 'train' or r.get('augmentation') == 'base']
    cap_ids, ep_ids = {r['capability_id'] for r in caps}, {r['episode_id'] for r in episodes}
    pairs = [r for r in pairs if r['capability_id'] in cap_ids and r['episode_id'] in ep_ids]
    assert positives and any(r['label'] for r in pairs) and any(not r['label'] for r in pairs)
    base_families = {r['scenario'] for r in episodes if r['split'] == 'train' and r.get('scenario')}
    if base_families != training_families:
        raise ValueError('base-only training loses a permission family; refusing confounded ablation')
    train_caps = {r['capability_id'] for r in caps if r['split'] == 'train'}
    train_eps = {r['episode_id'] for r in episodes if r['split'] == 'train' and r.get('sysdig_support')}
    train_labels = {bool(r['label']) for r in pairs if r['capability_id'] in train_caps and r['episode_id'] in train_eps}
    if train_labels != {False, True}: raise ValueError('base-only training needs positive and negative use pairs')
    for original, kept, key in ((list(rows(source/'episodes.jsonl')), episodes, 'episode_id'),
                                (list(rows(source/'capabilities.jsonl')), caps, 'capability_id')):
        assert {r[key] for r in original if r['split'] != 'train'} == {r[key] for r in kept if r['split'] != 'train'}
    target.mkdir(parents=True)
    for filename, data in (('capabilities.jsonl', caps), ('episodes.jsonl', episodes), ('pairs.jsonl', pairs)):
        with (target / filename).open('x') as handle:
            for row in data: handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    report = json.loads((source/'dataset_report.json').read_text())
    report['augmentation_ablation'] = {'removed': 'subject/path/https/context training instances only',
        'validation_test': 'unchanged', 'source': str(source), 'full_train_positive_pairs': len(positives),
        'training_families_retained': sorted(base_families), 'base_train_episodes': len(train_eps),
        'base_train_positive_pairs': len({(r['capability_id'],r['episode_id']) for r in pairs
            if r['capability_id'] in train_caps and r['episode_id'] in train_eps and r['label']})}
    native.dump(target/'dataset_report.json', report)
    return len(positives)


def train_base_a():
    reference = ROOT/'results/full_experiment/association_prefix_observed_actor_v1'
    cfg = json.loads((reference/'training_contract.json').read_text())['arguments']
    source = ROOT/cfg['pair_dir']; target = DATA/'base_only_pairs'; output = OUT/'A_base_only'
    count = no_augmentation_data(source, target)
    args = {**cfg, 'pair_dir': str(target), 'output_dir': str(output),
            'steps_per_epoch': math.ceil(count / cfg['batch_size'])}
    command = [sys.executable, str(ROOT/'src/train_association_v4.py')]
    for key, value in args.items():
        if isinstance(value, bool):
            if value: command.append('--'+key.replace('_','-'))
        else: command.extend(['--'+key.replace('_','-'), str(value)])
    subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT/'src/calibrate_association.py'), '--pair-dir', str(target),
        '--model-dir', str(output), '--output', str(output/'operating_point.json'), '--validation-only'], cwd=ROOT, check=True)


def weights_without_q(attention, observable):
    if not len(attention): return np.empty(0, dtype=np.float32)
    return attention / len(attention) if observable else np.zeros_like(attention)


def global_window_evidence(model,z,vector,length,observable):
    if length<1:raise ValueError('global window requires at least one event')
    score=(z@vector)/model.score['temperature']
    logit=score*model.score['evidence_scale']+model.score['evidence_bias']
    cutoff=model.score.get('validation_logit_threshold',0.)
    q=torch.sigmoid(logit-cutoff)
    if 'validation_logit_threshold' in model.score:q=q.masked_fill(logit<cutoff,0.)
    q=q.numpy();weight=q/length if observable else np.zeros_like(q)
    return weight@z.numpy(),q,weight


def overlay_space_required(cache_bytes):
    if cache_bytes <= 0: raise ValueError('matched cache size must be positive')
    # Same edge population/blob dimensions; allow 10% growth and B output space.
    return 6*1024**3 + (cache_bytes*11+9)//10 + 256*1024**2


def prepare(mode,model_dir=None,command_view='stored_v1',sparse=False,global_only=False,lexical_model=None):
    target = DATA/mode
    if target.exists(): raise ValueError(f'refusing existing overlay: {target}')
    matched = DATA/'no_usage_weight/permission.sqlite'
    required = (3*1024**3 if sparse else
                overlay_space_required(matched.stat().st_size) if matched.exists() else 10*1024**3)
    free = shutil.disk_usage(ROOT).free
    if free < required: raise ValueError(f'need {required} free bytes for next arm; nothing deleted')
    cfg = json.loads((common.FULL/'experiment_contract.json').read_text())['arguments']
    reference_model = ROOT/cfg['association_model']
    contract = native.validate(common.BASE, reference_model)
    model_dir = Path(model_dir) if model_dir is not None else (OUT/'A_base_only' if mode == 'no_augmentation' else reference_model)
    model = native.FrozenAssociation(model_dir)
    assert model.actor_policy == contract['association_actor_policy'] == 'observed_process_v1'
    assert contract.get('association_command_view', 'stored_v1') == 'stored_v1'
    source = common.ORIGINAL_CONNECT(common.BASE)
    total = source.execute('SELECT count(*) FROM edges').fetchone()[0]
    target.mkdir(parents=True)
    native.dump(target/'space_budget.json', {'free_at_start':free,'required':required,
        'matched_cache':str(matched) if matched.exists() else None,
        'runtime_free_floor':(2 if sparse else 6)*1024**3,'source_logs_copied':False,
        'storage':'sparse_zero' if sparse else 'dense','max_sparse_bytes':1024**3 if sparse else None})
    cache = sqlite3.connect(target/'permission.sqlite')
    cache.execute('CREATE TABLE association(edge INTEGER PRIMARY KEY,vector BLOB,probabilities BLOB,weights BLOB,support REAL)')
    done, stats = 0, {}
    def write(edge, vector, q, weight, support, stat):
        if not all(np.isfinite(x).all() for x in (vector,q,weight)): raise ValueError('nonfinite overlay')
        values=[np.asarray(x,dtype='<f2') for x in (vector,q,weight)]
        packed=[x.tobytes() if not sparse or np.any(x) else None for x in values]
        if not sparse or any(x is not None for x in packed) or support:
            cache.execute('INSERT INTO association VALUES(?,?,?,?,?)', (edge,*packed,float(support)))
        stat['edges'] += 1; stat['active'] += int(np.linalg.norm(vector)>0)
        stat['sum_norm'] += float(np.linalg.norm(vector)); stat['sum_q'] += float(np.sum(q)); stat['sum_w'] += float(np.sum(weight))
    try:
        for run,split in source.execute('SELECT run,split FROM runs ORDER BY run').fetchall():
            contexts = {i:json.loads(cards) for i,cards in source.execute('SELECT id,cards FROM contexts WHERE run=?',(run,))}
            encoded,streams,pending = {},{},[]
            stat = stats.setdefault(split,dict(edges=0,active=0,sum_norm=0.,sum_q=0.,sum_w=0.))
            def flush():
                if not pending: return
                if lexical_model is None:
                    vectors,states,masks,lengths = model.encode_events([{'sysdig_support':p[1]} for p in pending])
                for i,(edge,prefix,context,old_q,observable) in enumerate(pending):
                    if context not in encoded: encoded[context] = model.encode_context(contexts.get(context,[]))
                    z,units = encoded[context]
                    if not len(z):
                        write(edge,np.zeros(model.dim),np.empty(0),np.empty(0),0.,stat); continue
                    length=len(prefix) if lexical_model is not None else int(lengths[i])
                    if global_only or lexical_model is not None:
                        attention=np.full(len(z),1/length,dtype=np.float32)
                    elif model.state.get('score_version')=='fine_local_null_v1':
                        from fine_permission_score import late_attention
                        attention=late_attention(z,units,states[i,:length],masks[i,:length],model.score['temperature'])[:,-1].numpy()
                    else:
                        similarities=torch.einsum('kud,ld->kul',units,states[i,:length])
                        attention=torch.softmax(similarities.max(dim=1).values.masked_fill(~masks[i,:length][None],-1e9),dim=1)[:,-1].numpy()
                    if lexical_model is not None:
                        q=lexical_model.score(contexts.get(context,[]),prefix)
                        weight=q/length if observable else np.zeros_like(q)
                        vector=weight@z.numpy()
                    elif mode == 'no_usage_weight':
                        q=np.full(len(z),1/len(z),dtype=np.float32)
                        weight=weights_without_q(attention,observable)
                        vector=weight@z.numpy()
                    elif global_only:
                        vector,q,weight=global_window_evidence(model,z,vectors[i],length,observable)
                    else:
                        vector,q,weight,support,_,_=model.edge_evidence(z,units,vectors[i],states[i],masks[i],length)
                        vector,q,weight=vector.numpy(),q.numpy(),weight.numpy()
                        if not observable: vector[:]=0; weight[:]=0
                    if mode == 'no_usage_weight' and old_q.shape != q.shape: raise ValueError('candidate order/count changed')
                    write(edge,vector,q,weight,float(attention.max()) if observable else 0.,stat)
                pending.clear()
            for edge,src,dst,relation,raw,context,q_blob,left,right in source.execute('''SELECT e.id,e.src,e.dst,e.relation,e.dynamic,e.context,a.probabilities,e.src_attrs,e.dst_attrs
                FROM edges e JOIN main.association a ON a.edge=e.id WHERE e.run=? ORDER BY e.ts,e.line''',(run,)):
                dynamic=native.association_event_view(json.loads(raw),json.loads(left),json.loads(right),native.RELATIONS[relation],command_view)
                if dynamic['process_family']=='runc': write(edge,np.zeros(model.dim),np.empty(0),np.empty(0),0.,stat)
                else:
                    actor=permission_event_actor(src,dst,native.RELATIONS[relation],'observed_process_v1')
                    prefix=streams.setdefault(actor,CausalPermissionPrefix()).append(dynamic)
                    observable=any(t.startswith('cmd_resource=') for e in prefix for t in e['semantic_terms'])
                    pending.append((edge,prefix,context,np.frombuffer(q_blob,dtype='<f2'),observable))
                    if len(pending)>=128: flush()
            flush(); cache.commit()
            done=sum(s['edges'] for s in stats.values())
            print(json.dumps(dict(phase='cache',arm=mode,run=run,completed=done,total=total)),flush=True)
            if shutil.disk_usage(ROOT).free<(2 if sparse else 6)*1024**3: raise ValueError('disk safety floor; nothing deleted')
            if sparse and (target/'permission.sqlite').stat().st_size>1024**3: raise ValueError('sparse overlay exceeds 1 GiB budget; nothing deleted')
        assert done==total and cache.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    finally: source.close(); cache.close()
    contract.update(association_model=str(model_dir),association_sha256=native.digest(model_dir/'model.pt'),association_command_view=command_view,
        association_score_contract=model.score,association_inference_score=model.score,association_score_metadata_sha256=None,
        component_ablation={'removed':mode,'reference':str(common.FULL),'raw_and_gt':'unchanged'},
        association_cache=f'single deletion {mode}; original gate, prefix, candidates and attention retained')
    if global_only:
        contract['association_cache']='global z@v/T BCE score; original validation rejection; uniform1/prefix_length; no local interaction'
    if lexical_model is not None:
        contract['association_cache']='TF-IDF cosine similarity with association-validation cutoff; uniform1/prefix_length; no learned association score'
        contract['association_inference_score']={'version':'tfidf_cosine_v1','cutoff':lexical_model.cutoff,
            'q_semantics':'cosine similarity, not BCE probability','permission_embedding':'unchanged old A graph encoding used only to isolate association replacement'}
    metadata=model_dir/native.SCORE_METADATA
    if metadata.exists(): contract['association_score_metadata_sha256']=native.digest(metadata)
    native.dump(target/'dataset_contract.json',contract)
    native.dump(target/'permission_overlay.json',{'source':str(common.BASE),'rows':total,
        'source_contract_sha256':native.digest(common.BASE/'dataset_contract.json'),
        'cache_sha256':native.digest(target/'permission.sqlite'),'storage':'sparse_zero' if sparse else 'dense'})
    native.dump(target/'distribution.json',stats)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('reference','prepare','train','evaluate','train-base-a','summary'))
    parser.add_argument('arm',nargs='?',choices=('no_usage_weight','no_event_support','no_augmentation'))
    args=parser.parse_args(); configure(); torch.set_num_threads(1)
    if args.phase=='reference':
        OUT.mkdir(parents=True,exist_ok=True)
        native.dump(OUT/'protocol.json',{'reference':str(common.FULL),'reference_report':str(common.REFERENCE_REPORT),
            'full_mcc':0.3247494797032294,'dataset':str(common.BASE),'edges':4928848,
            'arms':['Full','no_usage_weight','no_event_support','no_augmentation','no_permission_conditioning'],
            'A_training':'50 epochs; base-only cycles to original updates/epoch; unchanged validation',
            'B_training':'reference config; 10 epochs; seed42; benign train only',
            'selection':'original benign validation rule; max plus causal CLONE scoring',
            'warning':'single exploratory seed; q/a deletions change evidence mass; not scale-independent proof'})
        common.reuse_runtime(); common.evaluate('R3')
    elif args.phase=='train-base-a': train_base_a()
    elif args.phase=='prepare':
        if args.arm=='no_event_support': common.prepare('R2')
        else: prepare(args.arm)
    elif args.phase in ('train','evaluate'):
        mode='R2' if args.arm=='no_event_support' else args.arm
        if args.phase=='train' and args.arm=='no_augmentation':
            # Only this arm replaces A; the reference B configuration is otherwise unchanged.
            cfg=json.loads((common.FULL/'experiment_contract.json').read_text())['arguments']
            cfg.update(dataset=DATA/mode,output=OUT/mode,association_model=OUT/'A_base_only',runtime_only=False,permission_only=True,resume=False)
            from types import SimpleNamespace
            for key in ('dataset','output','association_model','node_ground_truth','evaluation_truth','event_selector','baseline_nodes','treatment_nodes','thread_filter','permission_admission','frozen_runtime_dir'):
                if cfg.get(key) is not None: cfg[key]=Path(cfg[key])
            native.connect=common.overlay_connect
            native.train(SimpleNamespace(**cfg))
        elif args.phase=='train': common.train(mode)
        else: common.evaluate(mode)
    else:
        names={'Full':'R3','no_permission_conditioning':'R0','no_usage_weight':'no_usage_weight','no_event_support':'R2','no_augmentation':'no_augmentation'}
        native.dump(OUT/'comparison.json',{'reference':str(common.FULL),'scope':'full node data; exploratory held-out evaluation; no test-based selection',
            'variants':{label:json.loads((OUT/(name+'_clone.json')).read_text())['causal_clone'] for label,name in names.items()}})


if __name__=='__main__': main()
