"""Plot complete PR curves from the fixed released labeled population."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score,precision_recall_curve

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'outputs/runtime_pr')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    fig,axis=plt.subplots(figsize=(4.8,3.6));population=None
    for path in sorted((ROOT/'results/runtime/scores').glob('*.csv')):
        with path.open() as stream:rows=list(csv.DictReader(stream))
        ids={r['node_id'] for r in rows};assert len(ids)==len(rows)==20495
        if population is None:population=ids
        assert ids==population
        y=np.array([int(r['label']) for r in rows]);s=np.array([float(r['anomaly_score']) for r in rows])
        assert np.isfinite(s).all() and y.sum()==1535
        precision,recall,_=precision_recall_curve(y,s)
        axis.plot(recall,precision,lw=1.2,label=f'{path.stem} (AP={average_precision_score(y,s):.4f})')
    axis.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));axis.grid(alpha=.2)
    axis.legend(fontsize=7,frameon=False);fig.tight_layout()
    fig.savefig(args.output/'runtime_pr.pdf');fig.savefig(args.output/'runtime_pr.png',dpi=220);plt.close(fig)


if __name__=='__main__':main()
