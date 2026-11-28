"""Verify released observations only: no training, inference, or threshold tuning."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from scipy.stats import t
from sklearn.metrics import average_precision_score,auc,precision_recall_curve,precision_score,recall_score,f1_score,matthews_corrcoef

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/association'))
from evaluation_helpers import best_f1_threshold,binary
from feature_hash import feature_hash


def rows(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def close(actual,expected):assert math.isclose(float(actual),float(expected),rel_tol=1e-9,abs_tol=1e-11),(actual,expected)


def runtime():
    metrics=rows(ROOT/'results/runtime/runtime_pr_metrics.csv');population=None;labels=None
    for original in metrics:
        name='JANUS' if original['method']=='Our method' else original['method']
        data=rows(ROOT/f'results/runtime/scores/{name}.csv')
        mapping={r['node_id']:r for r in data};assert len(mapping)==len(data)==20495
        if population is None:population=set(mapping);labels={k:int(v['label']) for k,v in mapping.items()}
        assert set(mapping)==population and all(int(v['label'])==labels[k] for k,v in mapping.items())
        y=np.array([int(r['label']) for r in data]);s=np.array([float(r['anomaly_score']) for r in data]);pred=np.array([int(r['predicted_label']) for r in data])
        assert np.isfinite(s).all() and int(y.sum())==1535 and set(y)=={0,1}
        assert np.array_equal(pred,s>float(original['threshold']))
        for key,value in [('precision',precision_score(y,pred)),('recall',recall_score(y,pred)),('f1',f1_score(y,pred)),('mcc',matthews_corrcoef(y,pred)),('ap_average_precision',average_precision_score(y,s))]:close(value,original[key])
        p,r,_=precision_recall_curve(y,s);close(auc(r,p),original['pr_auc_trapezoidal'])
        print(f'{name}: verified {len(data)} nodes, F1={f1_score(y,pred):.6f}, MCC={matthews_corrcoef(y,pred):.6f}')


def association():
    folder=ROOT/'data/association';manifest=rows(folder/'split_manifest.csv');vocab=json.loads((folder/'training_event_vocab.json').read_text())
    features={};groups={};windows={}
    for split,expected in [('training',936),('calibration',468),('evaluation',468)]:
        selected={r['window_id']:r for r in manifest if r['split']==split};assert len(selected)==expected
        with (folder/f'{split}_feature_inputs.jsonl').open() as stream:episodes=[json.loads(line) for line in stream if line.strip()]
        assert {r['episode_id'] for r in episodes}==set(selected)
        for episode in episodes:assert feature_hash(episode,vocab)==selected[episode['episode_id']]['feature_hash']
        features[split]={r['feature_hash'] for r in selected.values()};groups[split]={r['execution_group_id'] for r in selected.values()};windows[split]=set(selected)
        pairs=rows(folder/f'{split}_pairs.csv');assert len(pairs)==13*expected
        assert len({(r['permission_id'],r['window_id']) for r in pairs})==len(pairs)
    for a,b in [('training','calibration'),('training','evaluation'),('calibration','evaluation')]:
        assert not features[a]&features[b] and not groups[a]&groups[b] and not windows[a]&windows[b]
    for directory in [ROOT/'results/association/lexical/tfidf',ROOT/'results/association/lexical/bm25',*[p/'evaluation' for p in (ROOT/'results/association/runs').iterdir()]]:
        cal=rows(directory/'calibration_scores.csv');ev=rows(directory/'evaluation_scores.csv')
        frozen=json.loads((directory/'calibration_frozen.json').read_text());metric=json.loads((directory/'metrics.json').read_text())
        threshold=best_f1_threshold([float(r['score']) for r in cal],[int(r['label']) for r in cal])
        close(threshold,frozen['threshold'])
        result=binary([float(r['score']) for r in ev],[int(r['label']) for r in ev],threshold)
        for key in ['precision','recall','f1']:close(result[key],metric[key])
        close(average_precision_score([int(r['label']) for r in ev],[float(r['score']) for r in ev]),metric['ap'])
    all_runs=rows(ROOT/'results/association/all_runs.csv');assert len(all_runs)==19 and all(r['status']=='complete' for r in all_runs)
    for summary in rows(ROOT/'results/association/seed_statistics.csv'):
        weights=tuple(float(x) for x in summary['weights'].strip('()').split(','))
        selected=[r for r in all_runs if tuple(float(r['lambda_'+k]) for k in ('multi','bce','rank'))==weights and float(r['margin'])==.15]
        values=[float(r[summary['metric']]) for r in selected];assert len(values)==3
        close(statistics.mean(values),summary['mean']);close(statistics.stdev(values),summary['sd'])
    print('Association: 1872 hashed windows; disjoint features/groups; 19 runs and calibration-only thresholds verified')


def efficiency():
    folder=ROOT/'results/efficiency';raw=rows(folder/'rq4_event_scaling_raw.csv');assert len(raw)==60
    assert len({(r['run_id'],r['processed_events_pct']) for r in raw})==60
    for row in rows(folder/'rq4_event_scaling_statistics.csv'):
        values=[r for r in raw if r['configuration']==row['configuration'] and r['processed_events_pct']==row['processed_events_pct']];assert len(values)==6
        for field,mean,sd in [('cumulative_time_s','time_mean_s','time_sd_s'),('peak_rss_mib','rss_mean_mib','rss_sd_mib')]:
            sample=[float(r[field]) for r in values];close(statistics.mean(sample),row[mean]);close(statistics.stdev(sample),row[sd])
    for row in rows(folder/'rq4_paired_time_summary.csv'):
        differences=[]
        for i in range(1,7):
            sample={r['configuration']:float(r['cumulative_time_s']) for r in raw if r['paired_run_id']==f'pair_{i:02d}' and r['processed_events_pct']==row['processed_events_pct']}
            differences.append(sample['JANUS']-sample['w/o permissions'])
        mean=statistics.mean(differences);half=t.ppf(.975,5)*statistics.stdev(differences)/math.sqrt(6)
        close(mean,row['mean_delta_s']);close(mean-half,row['ci95_low_s']);close(mean+half,row['ci95_high_s'])
    print('Efficiency: all 60 measurements, means, sample SDs, and paired confidence intervals verified')


if __name__=='__main__':
    runtime();association();efficiency();print('PASS: released results are internally reproducible; no new model run performed')
