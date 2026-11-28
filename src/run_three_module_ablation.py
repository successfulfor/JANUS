"""Runtime-only / global association / ordinary concat; frozen best reference."""
import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
import run_best_component_ablation as cache
from eval_causal_clone_node_score import replay

native=cache.native
ROOT=native.ROOT
OUT=ROOT/'results/full_experiment/three_module_ablation_v1'
DATA=ROOT/'data/three_module_ablation_v1'


def configure():
    cache.configure(); cache.OUT=OUT; cache.DATA=DATA
    cache.common.OUT=OUT; cache.common.DATA=DATA
    torch.set_num_threads(1)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('reference','prepare','train','evaluate','summary'))
    p.add_argument('arm',nargs='?',choices=('global_association','concat_fusion'))
    args=p.parse_args();configure()
    if args.phase=='reference':
        if OUT.exists():raise ValueError('refusing existing ablation')
        if shutil.disk_usage(ROOT).free<3*1024**3:raise ValueError('need3GiB free; nothing deleted')
        OUT.mkdir()
        cache.common.reuse_runtime()
        full=json.loads(cache.common.REFERENCE_REPORT.read_text())['permission']
        native.dump(OUT/'Full_clone.json',full)
        cfg=json.loads((cache.common.FULL/'experiment_contract.json').read_text())['arguments']
        native.dump(OUT/'protocol.json',{'reference':str(cache.common.FULL),'arguments':cfg,
            'arms':['Full','without_static_branch','global_association','concat_fusion'],
            'global_A':'same frozen A v4, already trained using global z@v/T BCE; only event interaction replaced by uniform attention',
            'concat':'same prior source decoder location; Linear([h,Projection(r)]); no learned gate, runtime fallback when r=0',
            'training':'B10epochs seed42 benign-only; same validation selection and max/CLONE node reducer',
            'limits':'single-seed exploratory evaluation; without static removes whole permission branch, not static alone; retained implementation not manuscript historical-edge method',
            'raw_and_GT':'unchanged; no new graph copies; sparse cache only'})
    elif args.phase=='prepare':
        if args.arm!='global_association':p.error('only global arm needs a new cache')
        cache.prepare('global_association',sparse=True,global_only=True)
    elif args.phase=='train':
        if args.arm is None:p.error('train requires arm')
        cfg=json.loads((cache.common.FULL/'experiment_contract.json').read_text())['arguments']
        dataset=DATA/args.arm if args.arm=='global_association' else cache.common.BASE
        if args.arm=='global_association':
            marker=json.loads((dataset/'permission_overlay.json').read_text())
            if native.digest(dataset/'permission.sqlite')!=marker['cache_sha256']:raise ValueError('cache changed')
        cfg.update(dataset=dataset,output=OUT/args.arm,runtime_only=False,permission_only=True,resume=False)
        if args.arm=='concat_fusion':cfg['prior_concat_fusion']=True
        # Reuse identical benign Word2Vec without copying or refitting it.
        target=OUT/args.arm
        target.mkdir()
        (target/'attributes.word2vec').symlink_to(cache.common.FULL/'attributes.word2vec')
        original_contract=json.loads((cache.common.FULL/'experiment_contract.json').read_text())
        original_contract.update(json.loads((dataset/'dataset_contract.json').read_text()))
        original_contract['arguments']=native.run_arguments(SimpleNamespace(**cfg))
        native.dump(target/'experiment_contract.json',original_contract)
        cfg['resume']=True
        for key in ('dataset','output','association_model','node_ground_truth','evaluation_truth','event_selector',
                    'baseline_nodes','treatment_nodes','thread_filter','permission_admission','frozen_runtime_dir'):
            if cfg.get(key) is not None:cfg[key]=Path(cfg[key])
        native.connect=cache.common.overlay_connect
        native.train(SimpleNamespace(**cfg))
    elif args.phase=='evaluate':
        if args.arm is None:p.error('evaluate requires arm')
        native.connect=cache.common.overlay_connect
        result=replay(OUT/args.arm,'permission_causal_prior_source')
        native.dump(OUT/(args.arm+'_clone.json'),result)
        print(json.dumps({'phase':'evaluated','arm':args.arm,**result['causal_clone']}),flush=True)
    else:
        names={'Full':'Full','without_static_branch':'R0',
               'global_association':'global_association','concat_fusion':'concat_fusion'}
        metrics={name:json.loads((OUT/(file+'_clone.json')).read_text())['causal_clone'] for name,file in names.items()}
        if {r['nodes'] for r in metrics.values()}!={20495}:raise ValueError('node counts differ')
        native.dump(OUT/'comparison.json',{'variants':metrics,'protocol':str(OUT/'protocol.json'),
            'GT_modified':False,'test_labels_used_for_selection':False})
        print(json.dumps({'phase':'completed','variants':metrics}),flush=True)


if __name__=='__main__':main()
