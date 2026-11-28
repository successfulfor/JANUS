"""Same frozen JANUS backbone; permission path on/off, six balanced CPU pairs."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
import time

from matched import *


def status(phase,**values):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    row=dict(phase=phase,time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),pid=os.getpid(),**values)
    path=OUT/'status.tmp';path.write_text(json.dumps(row,indent=2));path.replace(OUT/'status.json')
    print(json.dumps(row),flush=True)


def check_sources(protocol):
    for path,sha in protocol['files_sha256'].items():
        if digest(path)!=sha:raise ValueError('frozen source/input changed: '+path)
    db=DATA/'graph.sqlite'
    assert [db.stat().st_size,db.stat().st_mtime_ns]==protocol['database_stat']


def prepare():
    import native_node_detection as n
    import importlib.metadata
    if (OUT/'protocol.json').exists():raise ValueError('refusing existing protocol')
    old=read(OLD/'protocol.json')
    for path,sha in old['files_sha256'].items():assert digest(path)==sha,path
    assert 0 in os.sched_getaffinity(0)
    cfg=read(BEST/'experiment_contract.json')['arguments']
    assert cfg['permission_prior_source'] and not cfg['permission_history_edge_features']
    assert cfg['batch_size']==256 and cfg['neighbors']==20 and cfg['hidden']==128
    for name,source in sources(n).items():
        path=OUT/'sources'/f'{name}.py';path.parent.mkdir(exist_ok=True)
        with path.open('x') as stream:stream.write(source)
    with n.connect(DATA) as db:
        counts=db.execute("SELECT r.run,count(*) FROM runs r JOIN edges e ON e.run=r.run WHERE r.split='val' GROUP BY r.run ORDER BY r.run").fetchall()
    assert sum(c for _,c in counts)==COUNTS[-1]
    files=dict(old['files_sha256'])
    for path in [*(OUT/'sources').glob('*.py'),*(OUT/'scripts').glob('*.py')]:files[str(path)]=digest(path)
    protocol=dict(events=COUNTS[-1],checkpoints=list(COUNTS),pairs=6,order=old['order'],cpu=0,threads=1,seed=42,
        runs=counts,data=str(DATA),event_order_sha256=old['event_order_sha256'],database_stat=old['database_stat'],
        files_sha256=files,checkpoint=str(BEST/'permission_causal_prior_source.pt'),
        word2vec=str(BEST/'attributes.word2vec'),edge_width=4,node_width=128,
        scope='fixed JANUS backbone efficiency ablation; NOT independently trained Runtime-only detection result',
        off='same retained weights; bypass permission projection/gate/residual and remove permission SQL blobs/context updates; no 128-wide zero padding',
        timing='validation replay including evidence reads/state work; excludes imports/load/first-val-run warmup and association precompute',
        rss='whole fresh process cumulative ru_maxrss; same model assets retained in both arms, not minimal unloaded deployment RSS',
        checkpoints_note='20-80% exact committed-edge count inside unchanged batches, including that batch forward; 100% includes finalization',
        environment=dict(python=sys.version,platform=platform.platform(),packages={k:importlib.metadata.version(k) for k in ('torch','torch-geometric','numpy','gensim','scipy')},
                         page_cache='warm/uncontrolled; not cold-cache',cpu_affinity='fixed core, not isolated',load_average=os.getloadavg()),
        no_training=True,no_GT_or_test=True,no_original_result_changes=True,
        instrumentation='same per-event callback and nonoverlapping stage timers; fusion timer nested in forward, never added twice')
    save(OUT/'protocol.json',protocol)
    for name in ('logs','runs'):(OUT/name).mkdir()
    with (OUT/'rq4_event_scaling_raw.csv').open('x',newline='') as stream:csv.DictWriter(stream,fieldnames=FIELDS).writeheader()
    status('prepared',completed_runs=0,total_runs=12)


def worker(stage,repeat):
    import numpy as np
    import torch
    from gensim.models import Word2Vec
    import native_node_detection as n
    import paper_rigor_supplement  # Same import/RSS scope as retained RQ4.
    protocol=read(OUT/'protocol.json');check_sources(protocol)
    assert sorted(os.sched_getaffinity(0))==[0]
    torch.set_num_threads(1);torch.manual_seed(42)
    cfg=read(BEST/'experiment_contract.json')['arguments'];load_start=time.perf_counter()
    model=n.NodeDetector(128,128,cfg['hidden'],cfg['heads'],cfg['dropout'],aware=True,
        gate_bias=cfg['permission_gate_bias'],preserve_observed_attributes=cfg['preserve_observed_attributes'],
        history_edge_permission=False,prior_source_permission=True).eval().requires_grad_(False)
    model.load_state_dict(torch.load(protocol['checkpoint'],map_location='cpu',weights_only=True),strict=True)
    set_mode(model,stage,n,(OUT/'sources/off_forward.py').read_text())
    wv=Word2Vec.load(protocol['word2vec']).wv
    mode='full' if stage=='permission' else 'off'
    common=dict(node_score_reducer='max',causal_clone_score=True,permission_prior_source_context=stage=='permission')
    warm=compile_function((OUT/f'sources/{mode}.py').read_text(),n)
    with torch.no_grad():warm(model,DATA,'val',wv,128,256,20,max_runs=1,**common)
    load_seconds=time.perf_counter()-load_start
    meter=Meter();batch_items=[];batch_seconds=[];fusion_seconds=[];tick=fusion_tick=0.;permission_calls=0
    def pre(_,inputs):
        nonlocal tick
        tick=time.perf_counter()
    def post(_,inputs,result):batch_seconds.append(time.perf_counter()-tick);batch_items.append(len(inputs[8]))
    def fusion_pre(_,inputs):
        nonlocal fusion_tick,permission_calls
        fusion_tick=time.perf_counter();permission_calls+=1
    def decoder_pre(_,inputs):
        if stage=='permission':fusion_seconds.append(time.perf_counter()-fusion_tick)
    hooks=[model.register_forward_pre_hook(pre),model.register_forward_hook(post),
           model.prior_permission.register_forward_pre_hook(fusion_pre),model.decoder.register_forward_pre_hook(decoder_pre)]
    run_id=f'{stage}_{repeat:02d}';tracker=None
    with (OUT/'runs'/f'{run_id}.checkpoints.jsonl').open('x') as log, (OUT/'rq4_event_scaling_raw.csv').open('a',newline='') as raw:
        writer=csv.DictWriter(raw,fieldnames=FIELDS);diagnostics=[]
        def emit(row):
            writer.writerow(row);raw.flush()
            detail=dict(row,diagnostics=meter.snapshot());diagnostics.append(detail)
            log.write(json.dumps(detail)+'\n');log.flush()
            print(json.dumps(dict(phase='checkpoint',**row)),flush=True)
        replay=compile_function((OUT/f'sources/{mode}_measured.py').read_text(),n,meter,lambda:tracker.event_done())
        gc.callbacks.append(meter.gc_callback)
        tracker=Checkpoints(stage,repeat,emit)
        try:
            with torch.no_grad():loss,scores=replay(model,DATA,'val',wv,128,256,20,**common)
            elapsed=time.perf_counter()-tracker.start;tracker.finish(elapsed)
        finally:
            gc.callbacks.remove(meter.gc_callback)
            for hook in hooks:hook.remove()
    assert sum(batch_items)==COUNTS[-1] and np.isfinite(loss) and np.isfinite(list(scores.values())).all()
    assert permission_calls==(len(batch_items) if stage=='permission' else 0)
    expected=read(OLD/'runs/permission_01.json')['mean_edge_nll']
    if stage=='permission':assert abs(loss-expected)<=1e-12,(loss,expected)
    check_sources(protocol)
    save(OUT/'runs'/f'{run_id}.json',dict(complete=True,stage=stage,repeat=repeat,events=sum(batch_items),
        elapsed_seconds=elapsed,checkpoints=tracker.rows,diagnostics=diagnostics,mean_edge_nll=loss,
        full_nll_matches_historical=(abs(loss-expected)<=1e-12) if stage=='permission' else None,
        load_and_warmup_seconds=load_seconds,batch_items=batch_items,batch_seconds=batch_seconds,
        fusion_seconds=fusion_seconds,permission_projection_calls=permission_calls,nodes=len(scores),
        checkpoint_sha256=digest(protocol['checkpoint']),word2vec_sha256=digest(protocol['word2vec']),
        edge_width=4,node_width=128,cpu_affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),
        stage_seconds=meter.stages,GT_read=False,test_read=False,training_updates=0))


def run():
    import fcntl
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'started.json').exists():raise ValueError('already started; preserve previous run')
    protocol=read(OUT/'protocol.json');os.sched_setaffinity(0,{0})
    save(OUT/'started.json',dict(pid=os.getpid(),started=time.time()))
    completed=0
    try:
        for repeat,stages in enumerate(protocol['order'],1):
            for stage in stages:
                status('measuring',completed_runs=completed,total_runs=12,stage=stage,repeat=repeat)
                command=[sys.executable,'-B',str(Path(__file__).resolve()),'--worker',stage,'--repeat',str(repeat)]
                save(OUT/'logs'/f'{stage}_{repeat:02d}.command.json',dict(command=command,cpu=0,threads=1))
                with (OUT/'logs'/f'{stage}_{repeat:02d}.log').open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
                completed+=1
        subprocess.run([sys.executable,'-B',str(OUT/'scripts/report_matched.py')],check=True)
        status('complete',completed_runs=12,checkpoint_rows=60)
    except BaseException as exc:status('failed',completed_runs=completed,error=str(exc));raise


def launch():
    if (OUT/'launch_intent.json').exists():raise ValueError('duplicate launch refused')
    check_sources(read(OUT/'protocol.json'))
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg')
    command=[sys.executable,'-B',str(Path(__file__).resolve()),'--run']
    save(OUT/'launch_intent.json',dict(command=command,time=time.time()))
    with (OUT/'run.log').open('x') as log:
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT,start_new_session=True)
    save(OUT/'launch.json',dict(pid=process.pid,command=command,time=time.time()))
    print(json.dumps(dict(pid=process.pid,log=str(OUT/'run.log'))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true');group.add_argument('--launch',action='store_true')
    group.add_argument('--run',action='store_true');group.add_argument('--worker',choices=LABELS)
    parser.add_argument('--repeat',type=int,choices=range(1,7));args=parser.parse_args()
    if args.prepare:prepare()
    elif args.launch:launch()
    elif args.run:run()
    else:worker(args.worker,args.repeat)
