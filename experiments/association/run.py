"""Train predeclared association configurations; never select by evaluation F1."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--configuration');group.add_argument('--all',action='store_true')
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with (ROOT/'results/association/configurations.csv').open() as stream:configs=list(csv.DictReader(stream))
    selected=configs if args.all else [r for r in configs if r['run_id']==args.configuration]
    if not selected:parser.error('unknown configuration')
    args.output.mkdir(parents=True,exist_ok=False)
    for row in selected:
        out=args.output/row['run_id'] if args.all else args.output
        out.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-B',str(Path(__file__).with_name('train.py')),'--pair-dir',str(ROOT/'data/association/training_input'),
            '--output-dir',str(out/'model'),'--diagnostics-dir',str(out/'diagnostics'),
            '--epochs','50','--batch-size','24','--dim','128','--temperature','.12','--learning-rate','.001',
            '--device','cpu','--hard-negative-ratio','.5','--hard-margin',row['margin'],'--seed',row['seed'],
            '--lambda-multi',row['lambda_multi'],'--lambda-bce',row['lambda_bce'],'--lambda-rank',row['lambda_rank'],'--validation-only']
        env=dict(os.environ,PYTHONHASHSEED=row['seed'],PYTHONPATH=str(ROOT/'src'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        (out/'command.json').write_text(json.dumps(dict(configuration=row,command=command),indent=2))
        with (out/'train.log').open('x') as log:subprocess.run(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('trained',row['run_id'],flush=True)


if __name__=='__main__':main()
