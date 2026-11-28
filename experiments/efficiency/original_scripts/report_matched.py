"""Recompute all sixty observations; never discard slow runs or replace old data."""
import csv
import statistics as st

from matched import *
from report_scaling import interval,validate,write_csv
from plot_figure5 import plot


def report():
    protocol=read(OUT/'protocol.json')
    with (OUT/'rq4_event_scaling_raw.csv').open() as stream:rows=list(csv.DictReader(stream))
    validate(rows)
    runs=[read(OUT/f'runs/{stage}_{repeat:02d}.json') for repeat in range(1,7) for stage in LABELS]
    assert all(r['complete'] and r['edge_width']==4 and r['node_width']==128 for r in runs)
    assert len({r['checkpoint_sha256'] for r in runs})==len({r['word2vec_sha256'] for r in runs})==1
    assert all(r['batch_items']==runs[0]['batch_items'] and r['nodes']==runs[0]['nodes'] for r in runs)
    for stage in LABELS:
        selected=[r for r in runs if r['stage']==stage]
        assert max(r['mean_edge_nll'] for r in selected)-min(r['mean_edge_nll'] for r in selected)<=1e-12
    assert all(r['full_nll_matches_historical'] for r in runs if r['stage']=='permission')
    for run in runs:
        for point in run['checkpoints']:
            matches=[r for r in rows if r['run_id']==point['run_id'] and int(r['processed_events_pct'])==point['processed_events_pct']]
            assert len(matches)==1
            assert float(matches[0]['cumulative_time_s'])==point['cumulative_time_s']
            assert float(matches[0]['peak_rss_mib'])==point['peak_rss_mib']
    statistics=[];paired=[];paired_summary=[]
    for pct in (20,40,60,80,100):
        means={}
        for label in LABELS.values():
            subset=[r for r in rows if int(r['processed_events_pct'])==pct and r['configuration']==label]
            times=[float(r['cumulative_time_s']) for r in subset];memory=[float(r['peak_rss_mib']) for r in subset]
            mean,sd,lo,hi=interval(times);means[label]=mean
            statistics.append(dict(processed_events_pct=pct,configuration=label,n=6,time_mean_s=mean,time_sd_s=sd,
                time_ci95_low_s=lo,time_ci95_high_s=hi,rss_mean_mib=st.mean(memory),rss_sd_mib=st.stdev(memory),rss_max_mib=max(memory)))
        values=[]
        for repeat in range(1,7):
            by={r['configuration']:float(r['cumulative_time_s']) for r in rows if int(r['processed_events_pct'])==pct and r['paired_run_id']==f'pair_{repeat:02d}'}
            delta=by['JANUS']-by['w/o permissions'];values.append(delta)
            paired.append(dict(processed_events_pct=pct,paired_run_id=f'pair_{repeat:02d}',janus_minus_runtime_s=delta))
        mean,sd,lo,hi=interval(values)
        paired_summary.append(dict(processed_events_pct=pct,n_pairs=6,mean_delta_s=mean,sd_delta_s=sd,
            ci95_low_s=lo,ci95_high_s=hi,ratio_of_mean_time_overhead_pct=100*(means['JANUS']/means['w/o permissions']-1)))
    write_csv(OUT/'rq4_event_scaling_statistics.csv',statistics)
    write_csv(OUT/'rq4_paired_time_differences.csv',paired)
    write_csv(OUT/'rq4_paired_time_summary.csv',paired_summary)
    phases=[];telemetry=[]
    for run in runs:
        phases.append(dict(configuration=LABELS[run['stage']],repeat=run['repeat'],total_seconds=run['elapsed_seconds'],
            forward_seconds=sum(run['batch_seconds']),fusion_within_forward_seconds=sum(run['fusion_seconds']),
            history_io_seconds=run['stage_seconds'].get('history_io',0.),
            permission_prepare_seconds=run['stage_seconds'].get('permission_prepare',0.),
            permission_update_seconds=run['stage_seconds'].get('permission_update',0.),
            permission_projection_calls=run['permission_projection_calls']))
        for detail in run['diagnostics']:
            d=detail['diagnostics']
            telemetry.append(dict(run_id=detail['run_id'],processed_events_pct=detail['processed_events_pct'],
                **{k:v for k,v in d.items() if not isinstance(v,(dict,list,tuple))}))
    write_csv(OUT/'rq4_phase_times.csv',phases)
    # Optional kernel fields can be missing; use a union rather than dropping rows.
    fields=list(dict.fromkeys(k for row in telemetry for k in row))
    with (OUT/'rq4_process_telemetry.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(telemetry)
    save(OUT/'summary.json',dict(complete=True,records=60,statistics=statistics,paired=paired_summary,
        same_checkpoint_and_word2vec=True,same_edge_width=4,no_retraining=True,
        full_nll_reproduced=True,no_original_results_changed=True,
        scope=protocol['scope'],timing=protocol['timing'],rss=protocol['rss'],
        warning='Six repetitions on one shared host; affinity is not isolation. Fusion timer is nested in forward and must not be added twice. No speedup or overhead sign is assumed.'))
    plot(OUT)
    print(json.dumps(dict(phase='report_complete',records=60,paired_100=paired_summary[-1],figure=str(OUT/'figure5.pdf'))),flush=True)


if __name__=='__main__':report()
