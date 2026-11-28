"""Isolated measurement views; production source and frozen weights stay untouched."""
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/rq4_event_scaling_20261120'
sys.path.insert(0,str(ROOT/'src'))
sys.path.append(str(OLD/'scripts'))
from measure_scaling import DATA,BEST,COUNTS,FIELDS,LABELS,Checkpoints,digest


def read(path):return json.loads(Path(path).read_text())


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False)


def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('source anchor missing or ambiguous: '+old[:100])
    return text.replace(old,new)


def sources(module):
    full=inspect.getsource(module.pass_split)
    start=full.index('                for offset in range(0, len(wanted), 500):')
    end=full.index('                rel = torch.tensor(',start)
    assert 'association a ON a.edge=e.id' in full[start:end]
    off=full[:start]+'''                for offset in range(0, len(wanted), 500):
                    subset = wanted[offset:offset + 500]
                    sql = 'SELECT e.id,e.relation,e.src FROM edges e WHERE e.id IN (' + ','.join('?' for _ in subset) + ')'
                    history.update({i: (r, None, None, None, None, None, owner)
                                    for i, r, owner in db.execute(sql, subset)})
'''+full[end:]
    for old,new in (
        ('perm = np.zeros((len(eids), permission_dim), dtype=np.float32)','perm = None'),
        ('current_perm = np.zeros((len(batch), permission_dim), dtype=np.float32)','current_perm = None'),
        ('confidence = np.zeros(len(eids), dtype=np.float32)','confidence = None'),
        ('torch.from_numpy(perm), torch.from_numpy(confidence), torch.from_numpy(current_perm)','None, None, None')):
        off=replace_once(off,old,new)
    assert 'association a ON a.edge=e.id' not in off
    forward=replace_once(inspect.getsource(module.NodeDetector.forward),
        '        if self.prior_permission is not None:',
        '        if self.prior_permission is not None and self.prior_source_permission:')
    # inspect returns a class method with four-space indentation.
    import textwrap
    forward=textwrap.dedent(forward)
    result={'full':full,'off':off,'off_forward':forward}
    for mode in ('full','off'):
        text=result[mode]
        for name,start_anchor,end_anchor in (
            ('history_io','                history = {}\n','                rel = torch.tensor('),
            ('permission_prepare','                perm = ','                # Current target attributes are labels only;'),
            ('permission_update','                if model.prior_source_permission and permission_prior_source_context:\n','                # Only now reveal the just-scored edge')):
            text=replace_once(text,start_anchor,"                _rq4_start('"+name+"')\n"+start_anchor)
            text=replace_once(text,end_anchor,"                _rq4_stop('"+name+"')\n"+end_anchor)
        anchor='                        attrs[lookup[node]] = torch.from_numpy(feature(raw_attrs, wv, command_context))\n'
        text=replace_once(text,anchor,anchor+'                    _rq4_event_done()\n')
        result[mode+'_measured']=text
    return result


def compile_function(text,module,meter=None,event_done=lambda:None):
    scope=dict(module.__dict__,_rq4_start=meter.start_stage if meter else lambda _:None,
               _rq4_stop=meter.stop_stage if meter else lambda _:None,_rq4_event_done=event_done)
    exec(compile(text,'<matched-rq4-only>','exec'),scope)
    return scope['forward' if text.startswith('def forward(') else 'pass_split']


def set_mode(model,stage,module,forward_source):
    if stage not in LABELS:raise ValueError(stage)
    assert not model.history_edge_feature_layout and model.prior_permission is not None
    if stage=='runtime':
        model.aware=False;model.prior_source_permission=False
        model.forward=types.MethodType(compile_function(forward_source,module),model)
    assert model.encoder.conv.lin_edge.weight.shape[1]==4
    assert model.encoder.conv2.lin_edge.weight.shape[1]==4


def optional_integer(path):
    try:return int(Path(path).read_text().strip())
    except (OSError,ValueError):return None


class Meter:
    def __init__(self):
        self.stages={};self.ticks={};self.gc_seconds=0.;self.gc_count=0;self.gc_tick=None
        self.base=self.process();self.cpu_begin=time.process_time()
    def start_stage(self,name):self.ticks[name]=time.perf_counter()
    def stop_stage(self,name):
        self.stages[name]=self.stages.get(name,0.)+time.perf_counter()-self.ticks.pop(name)
    def gc_callback(self,phase,info):
        if phase=='start':self.gc_tick=time.perf_counter()
        elif self.gc_tick is not None:
            self.gc_seconds+=time.perf_counter()-self.gc_tick;self.gc_count+=1;self.gc_tick=None
    @staticmethod
    def process():
        usage=resource.getrusage(resource.RUSAGE_SELF)
        data={key:getattr(usage,key) for key in ('ru_utime','ru_stime','ru_minflt','ru_majflt','ru_nvcsw','ru_nivcsw')}
        try:
            values=Path('/proc/self/schedstat').read_text().split()
            data.update(scheduled_cpu_ns=int(values[0]),runqueue_wait_ns=int(values[1]))
        except (OSError,ValueError,IndexError):pass
        try:
            for row in Path('/proc/self/io').read_text().splitlines():
                key,value=row.split(':');data['io_'+key]=int(value)
        except (OSError,ValueError):pass
        return data
    def snapshot(self):
        data={k:v-self.base[k] for k,v in self.process().items() if k in self.base}
        data.update(process_cpu_seconds=time.process_time()-self.cpu_begin,gc_seconds=self.gc_seconds,
            gc_collections=self.gc_count,stage_seconds=dict(self.stages),load_average=os.getloadavg(),
            cpu_frequency_khz=optional_integer('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'),
            gc_enabled=gc.isenabled())
        try:data['cpu0_stat']=next(row for row in Path('/proc/stat').read_text().splitlines() if row.startswith('cpu0 '))
        except (OSError,StopIteration):data['cpu0_stat']=None
        try:data['memory_pressure']=Path('/proc/pressure/memory').read_text().strip()
        except OSError:data['memory_pressure']=None
        return data
