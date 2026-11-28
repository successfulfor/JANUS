"""Figure 5: measured means only; no interpolation or smoothing."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(out):
    with (out/'rq4_event_scaling_statistics.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==10
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'ps.fonttype':42,'axes.linewidth':.7})
    fig,left=plt.subplots(figsize=(5.4,3.35));right=left.twinx()
    colors=['#3977A5','#E48B38'];x=np.arange(5);width=.29
    legends=[]
    for index,label in enumerate(('w/o permissions','JANUS')):
        selected=sorted((r for r in rows if r['configuration']==label),key=lambda r:int(r['processed_events_pct']))
        positions=x+(index-.5)*.34
        bars=left.bar(positions,[float(r['time_mean_s']) for r in selected],width,
                      yerr=[float(r['time_sd_s']) for r in selected],capsize=2,
                      error_kw=dict(lw=.7,capthick=.7),color=colors[index],
                      edgecolor=colors[index] if index==0 else '#89521D',
                      hatch=None if index==0 else '///',linewidth=.65,zorder=2)
        line,=right.plot(positions,[float(r['rss_mean_mib']) for r in selected],
                         color=colors[index],marker='o' if index==0 else 's',
                         markersize=4,linewidth=1.35,zorder=4)
        legends += [(bars[0],f'{label}: time'),(line,f'{label}: RSS')]
    left.set_xticks(x,['20%','40%','60%','80%','100%'])
    left.set_xlabel('Processed Events (%)');left.set_ylabel('Processing Time (s)')
    right.set_ylabel('Peak RSS (MiB)')
    left.set_ylim(0,max(float(r['time_mean_s'])+float(r['time_sd_s']) for r in rows)*1.22)
    right.set_ylim(0,max(float(r['rss_mean_mib']) for r in rows)*1.22)
    left.set_xlim(-.6,4.6);left.grid(axis='y',alpha=.2,linewidth=.6,zorder=0)
    left.spines['top'].set_visible(False);right.spines['top'].set_visible(False)
    ordered=[legends[i] for i in (0,2,1,3)]
    fig.legend([r[0] for r in ordered],[r[1] for r in ordered],ncol=2,frameon=False,
               loc='upper center',bbox_to_anchor=(.49,1.015),fontsize=8,
               columnspacing=1.2,handlelength=1.8)
    fig.subplots_adjust(left=.13,right=.86,bottom=.17,top=.80)
    fig.savefig(out/'figure5.pdf',bbox_inches='tight')
    fig.savefig(out/'figure5.png',dpi=250,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    import argparse
    import shutil
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=root/'results/efficiency')
    parser.add_argument('--output',type=Path,default=root/'outputs/figure5')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(args.results/'rq4_event_scaling_statistics.csv',args.output/'rq4_event_scaling_statistics.csv')
    plot(args.output)
