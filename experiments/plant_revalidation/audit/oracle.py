"""Independent physical + record checks for the four-pass 8265e00 production challenge.

No imports of plant_guard, handoffs or the simulator. Times are simulation steps.
"""
import io
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
LAYOUT = json.loads((HERE / 'layout.json').read_bytes())
PLAN = LAYOUT['schedule']
HZ = 120
PHASES = {
    'SUPPLY_DOCK': 'amr', 'BACK_LOADED': 'amr', 'VERIFY_TORCH': 'torch',
    'PREFLOW': 'torch', 'POSTFLOW': 'torch', 'UNCLAMP': 'jig',
    'AMR_CLEAR': 'amr', 'TRANSPORT': 'amr', 'WRIST_RESET': 'inspection',
    'RGB_SCAN': 'inspection', 'RETRACT_OPEN': 'rack'}
SLOTS = ['REWELD', 'SHIPPING', 'REJECT', 'SHIPPING2']
VERDICTS = ['REWORK', 'PASS', 'FAIL', 'PASS']
BARRIERS = sorted((i for i,s in enumerate(PLAN) if s['phase'] in PHASES),
                   key=lambda i:PLAN[i]['end'])
FAULTS = {(1,'VERIFY_TORCH'):'delay', (1,'PREFLOW'):'noise',
          (3,'RGB_SCAN'):'drop', (4,'PREFLOW'):'combined'}
NOMINAL = max(s['end'] for s in PLAN)


def sha(f):
    with Path(f).open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def as_key(s):
    return '/'.join(str(s[k]) for k in ('part_id','attempt','group','phase','end'))


def boundary(i):
    s=PLAN[i]
    return dict(number=i, part=s['part_id'], attempt=s['attempt'], cycle=s['cycle'],
                group=s['group'], phase=s['phase'], tick=s['end'], key=as_key(s))


def kind(s):
    if s['phase']=='RETRACT_OPEN' and s['group']=='LOAD':
        return 'jig'
    return PHASES[s['phase']]


def channel(s):
    return dict(rack='rack_n', amr='cradle_n', jig='source_n',
                torch='source_n', inspection='target_n')[kind(s)]


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def close(x,y,eps=1e-8):
    if isinstance(x,(list,tuple)):
        return isinstance(y,(list,tuple)) and len(x)==len(y) and all(
            close(u,v,eps) for u,v in zip(x,y))
    if finite(x):
        return finite(y) and abs(x-y)<=eps
    return type(x)==type(y) and x==y


def match_subset(meas,expected,mark):
    for k,v in expected.items():
        require(k in meas and close(meas[k],v,2e-6 if k=='tilt' else 1e-8), f'{mark} {k}: {meas.get(k)!r} vs {v!r}')


def raw(s,r):
    k=kind(s)
    rails=r[channel(s)]
    if k=='amr':
        ref=r['cradle_m']
        axis=[-math.sin(r['yaw_rad']),math.cos(r['yaw_rad']),0.]
    elif k in ('jig','torch'):
        ref,axis=LAYOUT['jig'],[0.,1.,0.]
    elif k=='inspection':
        ref,axis=LAYOUT['bench'],[1.,0.,0.]
    else:
        slot=SLOTS[s['cycle']-1]
        rails=rails[slot]
        ref,axis=LAYOUT['racks'][slot],[1.,0.,0.]
    return dict(xyz=r['center_m'],axis=r['axis'],rails=rails,clamps=r['clamp_n'],
                pads=r['pads_n'],locks=r.get('locks'),ref=ref,refaxis=axis,
                gripper_xyz_m=r.get('gripper_xyz_m'))


def check_vector(v,n,label,nonnegative=False):
    require(len(v)==n and all(finite(x) and (x>=0 or not nonnegative) for x in v),label)


def observation(s,a):
    for k,n in [('xyz',3),('axis',3),('ref',3),('refaxis',3),
                ('rails',4),('clamps',4),('pads',2)]:
        check_vector(a[k],n,k,k in ('rails','clamps','pads'))
    u,v=a['axis'],a['refaxis']
    require(max(abs(1-math.hypot(*q)) for q in (u,v))<1e-5,'invalid direction magnitude')
    # atan2 is numerically stable even when axes are nearly parallel.
    cross=math.hypot(*(u[i-2]*v[i-1]-u[i-1]*v[i-2] for i in range(3)))
    tilt=math.degrees(math.atan2(cross,abs(sum(x*y for x,y in zip(u,v)))))
    tool=kind(s)=='torch'
    locked=True
    if tool or s['phase']=='UNCLAMP':
        expected={'torch_flange':tool,'gripper_flange':not tool,'gripper_rack':tool,'torch_rack':not tool}
        locked=a['locks']==expected
        if tool:
            check_vector(a['gripper_xyz_m'],3,'gripper position')
            locked=locked and math.dist(a['xyz'],a['gripper_xyz_m'])>=.095
    return dict(front=a['rails'][0]+a['rails'][1],rear=a['rails'][2]+a['rails'][3],
                pad=max(a['pads']),clamp=min(a['clamps']) if tool else None,
                error=1000*math.dist(a['xyz'],a['ref']),tilt=tilt,locked=locked)


def acceptable(m,torch):
    spec={'front':(.01,math.inf),'rear':(.01,math.inf),'error':(0,3),'tilt':(0,1),'pad':(0,.01)}
    if torch:
        spec['clamp']=(1,math.inf)
    elif m.get('clamp') is not None:
        return False
    return m.get('locked') is True and all(finite(m.get(k)) and lo<=m[k]<=hi for k,(lo,hi) in spec.items())


def read_phase(stem,i,partial=False):
    path=stem.with_suffix('.ticks')/f'{i:04d}.jsonl.gz'
    if not path.is_file() and partial:
        return []
    s=PLAN[i]
    rows=[]
    try:
        with gzip.open(path) as f:
            for j,line in enumerate(f,s['begin']+1):
                r=json.loads(line)
                require((r['phase'],r['group'])==(s['phase'],s['group']) and
                        close(r['time_s']*HZ,j),f'misassigned phase {i} at {j}')
                rows.append(r)
    except (json.JSONDecodeError,EOFError):
        if not partial:
            raise
        return []
    if len(rows)!=s['end']-s['begin'] and partial:
        return []
    require(len(rows)==s['end']-s['begin'],f'phase {i} incomplete')
    return rows


def audit_windows(stem,out,partial=False):
    windows={}
    with gzip.GzipFile(str(out/'raw_windows.jsonl.gz'),'xb',mtime=0) as binary, io.TextIOWrapper(
            binary,encoding='utf8',newline='\n') as stream:
        for i in BARRIERS:
            s=PLAN[i]
            rows=read_phase(stem,i,partial)
            if not rows:
                continue
            require(len(rows)>=31,'missing handoff context')
            p=[]
            for t,r in enumerate(rows[-31:],-30):
                a=raw(s,r)
                m=observation(s,a)
                j=dict(**boundary(i),t=t,actual=a,truth=m,
                       physical_ok=acceptable(m,kind(s)=='torch'))
                stream.write(json.dumps(j,allow_nan=False,separators=(',',':'))+'\n')
                p.append((r,j))
            windows[i]=p
    return windows


def stats(rows):
    require(len(rows)>0,'empty window')
    vals=[r['truth']for r in rows]
    return dict(n=len(rows), min_front_n=min(m['front']for m in vals),
                min_rear_n=min(m['rear']for m in vals),max_pad_n=max(m['pad']for m in vals),
                min_clamp_n=min((m['clamp']for m in vals if m['clamp'] is not None),default=None),
                max_error_mm=max(m['error']for m in vals),max_tilt_deg=max(m['tilt']for m in vals),
                physical_violations=sum(not r['physical_ok'] for r in rows))


def successor(i):
    s=PLAN[i]
    candidates=[j for j,r in enumerate(PLAN) if r['part_id']==s['part_id'] and
                r['begin']==s['end'] and r['phase'] not in ('BACK_EMPTY','BACK_STOCK')]
    if not candidates and (s['phase']=='RETRACT_OPEN' and s['group']=='SORT'):
        candidates=[j for j,r in enumerate(PLAN) if r['begin']==s['end'] and r['phase']=='SEEK_REWELD']
    require(len(candidates)<=1,'ambiguous successor')
    return candidates[0] if candidates else None


def onset(stem,i,anchor,release_step,partial=False):
    """Classify starts from observed feedback, not state names. Final rack has no successor."""
    s=PLAN[i]
    j=successor(i)
    if j is None:
        return dict(onset_kind='terminal_rack',successor=None)
    p=PLAN[j]
    follow=read_phase(stem,j,partial)
    out=dict(successor=p['phase'],next_stage=p['group'],next_number=j)
    if not follow or not anchor:
        return dict(**out,onset_kind='unavailable')
    phase=s['phase']
    if p['phase']=='RGB_SCAN':
        # Scan sample #0 occurs at rel=1. Optical verification is performed in products().
        label='first_rgb'
        motion=[True]
    elif p['phase']=='CLAMP_CLOSE':
        label='four_clamps_loaded'
        motion=[min(r['clamp_n'])>=1 for r in follow]
    elif p['phase']=='UNLOAD_APPROACH':
        # The previous TCP path belongs to the other arm.
        label='receiver_joint_gt_0.1mrad'
        motion=[math.dist(r['receiver_rad'],anchor['receiver_rad'])>.0001 for r in follow]
    else:
        field=('torch_tcp_m' if kind(s)=='torch' else 'cradle_m' if phase=='AMR_CLEAR'
               else 'tcp_m')
        label=field.replace('_m','')+'_gt_0.1mm'
        motion=[math.dist(r[field],anchor[field])>.0001 for r in follow]
    rel=next((k+1 for k,b in enumerate(motion) if b),None)
    out.update(onset_kind=label,measured_after_go_ticks=rel,
               measured_sim_tick=release_step+rel if rel is not None else None)
    if rel is not None:
        # Lift, support and welding are different. Only compare unchanged support channels.
        r=follow[rel-1]
        if p['phase']!='SEEK_REWELD':
            a=raw(s,r)
            if kind(s)=='torch' and r.get('locks') is None:
                out['at_motion_physical_ok']=None
            else:
                # A subsequent pickup may have no lock channels in its phase journal.
                # Evaluate current support without substituting an earlier lock observation.
                val=observation(s,a)
                if s['phase']=='UNCLAMP' and r.get('locks') is None:
                    out['at_motion_lock_observed']=False
                out.update(at_motion_support_ok=min(val['front'],val['rear'])>=.01,
                           at_motion_rear_N=val['rear'],at_motion_front_N=val['front'])
    return out
