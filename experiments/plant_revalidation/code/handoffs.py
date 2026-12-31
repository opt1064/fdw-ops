"""45 handoffs in the four-pass FDW parallel schedule. No simulator imports."""
import csv, math, json, random
from plant_guard import Guard

POINTS={
 ('SUPPLY','SUPPLY_DOCK'):'cradle',('BACK','BACK_LOADED'):'cradle',
 ('LOAD','RETRACT_OPEN'):'jig',('COUPLE','VERIFY_TORCH'):'torch',
 ('TRACE','PREFLOW'):'torch',('TRACE','POSTFLOW'):'torch',
 ('RELEASE','UNCLAMP'):'jig',('DELIVER','AMR_CLEAR'):'cradle',
 ('DELIVER','TRANSPORT'):'cradle',('CLEAR','WRIST_RESET'):'inspection',
 ('VISION','RGB_SCAN'):'inspection',('SORT','RETRACT_OPEN'):'rack',
 ('RELOAD','AMR_CLEAR'):'cradle'}
FAULTS={(1,'VERIFY_TORCH'):'delay',(1,'PREFLOW'):'noise',(3,'RGB_SCAN'):'drop',(4,'PREFLOW'):'combined'}

def condition(s):
    return POINTS.get((s['group'],s['phase']))

def hold_channels(s,forces,rack_order,carriage,slot):
    """Decode only this physics step. No last-row fallback for a missing support."""
    kind=condition(s)
    ordered=tuple(rack_order)
    if kind is None or not ordered or len(set(ordered))!=len(ordered):
        raise ValueError('unknown hold support')
    if len(forces)!=24+4*len(ordered) or not all(math.isfinite(v) and v>=0 for v in forces):
        raise ValueError('invalid contact vector')
    b=len(forces)-4
    amr=b if s.get('carrier')=='B' else 4
    if kind=='cradle' and s.get('carrier') not in ('A','B'):
        raise ValueError('missing carrier identity')
    slot_start=20+4*ordered.index(slot) if kind=='rack' else None
    selected={'cradle':amr,'torch':0,'jig':0,'inspection':8,'rack':slot_start}[kind]
    if any(v>.01 and i//4!=selected//4 and not (kind=='torch' and i//4==3)
           for i,v in enumerate(forces)):
        raise ValueError('foreign contact during hold')
    out=dict(source_n=forces[:4],target_n=forces[8:12],clamp_n=forces[12:16],
             cradle_n=forces[amr:amr+4],rack_n={k:forces[20+4*j:24+4*j] for j,k in enumerate(ordered)})
    if kind=='cradle':
        if len(carriage)!=4 or not all(math.isfinite(v) for v in carriage):
            raise ValueError('invalid carrier feedback')
        out.update(cradle_m=carriage[:3],yaw_rad=carriage[3])
    return out

def read_sample(s,row,report):
    kind=condition(s)
    locks=row.get('locks')
    clamp=kind=='torch'
    align=[0.,1.,0.]
    ok=True
    if kind=='cradle':
        ref=row['cradle_m']
        yaw=row['yaw_rad']
        align=[-math.sin(yaw),math.cos(yaw),0.]
        rails=row['cradle_n']
    elif kind in ('jig','torch'):
        ref=report['fixtures'][0]['jig']['center_parent_m']
        rails=row['source_n']
        if clamp or s['phase']=='UNCLAMP':
            ok=(locks==dict(torch_flange=clamp,torch_rack=not clamp,gripper_flange=not clamp,gripper_rack=clamp))
            if clamp:ok=ok and math.dist(row['gripper_xyz_m'],row['center_m'])>=.095
    else:
        align=[1.,0.,0.]
        if kind=='rack':
            slot=report['cycles'][s['cycle']-1]['slot']
            ref=report['outputs'][slot]['center_stage_m']
            rails=row['rack_n'][slot]
        else:
            ref=report['station']['seat_m']
            rails=row['target_n']
    axis=row['axis']
    dot=sum(x*y for x,y in zip(axis,align))/math.hypot(*axis)
    m=dict(front=float(sum(rails[:2])),rear=float(sum(rails[2:])),
           error=1000*math.dist(ref,row['center_m']),tilt=math.degrees(math.acos(min(1.,abs(dot)))),
           clamp=float(min(row['clamp_n'])) if clamp else None,pad=float(max(row['pads_n'])),locked=bool(ok))
    raw=dict(xyz=row['center_m'],axis=axis,rails=rails,clamps=row['clamp_n'],pads=row['pads_n'],
             locks=locks,ref=ref,refaxis=align,gripper_xyz_m=row.get('gripper_xyz_m'))
    return m,raw

class Barrier:
    def __init__(self,s,policy,clean):
        self.s=s
        self.key='/'.join(str(s[k]) for k in ('part_id','attempt','group','phase','end'))
        self.ctl=Guard(policy,self.key)
        self.baseline=Guard('P',self.key)
        self.fault='clean' if clean else FAULTS.get((s['cycle'],s['phase']),'clean')
        self.pending={}
        self.rng=random.Random(823000+s['end'])
    def sample(self,t,row,report,wall,q,q2,cmd,cmd2,arc):
        s=self.s
        truth,raw=read_sample(s,row,report)
        packet=dict(id=self.key,source='fixture',acq=t,rx=t,**truth)
        tag=self.fault
        if -7<=t<169:
            if tag=='combined':tag='delay' if t<50 else 'drop' if t<110 else 'noise'
            if tag=='delay':packet['rx']+=18
            if tag=='drop':packet=None
            if tag=='noise':
                # Downward bias plus random jitter on the rear transducer; physical contact is unaltered.
                packet['rear']=max(0.,packet['rear']-10.+self.rng.uniform(-1.5,1.5))
                packet['error']=max(0.,packet['error']+3.8+self.rng.uniform(-.35,.35))
        if packet:self.pending.setdefault(packet['rx'],[]).append(packet)
        packets=self.pending.pop(t,[])
        state=self.ctl.update(t,packets)
        old=self.baseline.update(t,packets)
        return dict(tick=s['end'],t=t,wall=wall,cycle=s['cycle'],group=s['group'],phase=s['phase'],
                    part=s['part_id'],attempt=s['attempt'],policy=self.ctl.policy,fault=self.fault,key=self.key,
                    truth=truth,packets=packets,state=state,p_state=old,streak=self.ctl.live_count,
                    proof=self.ctl.proof,q=q,q2=q2,cmd=cmd,cmd2=cmd2,actual=raw,arc=bool(arc),
                    torch_tcp_m=row.get('torch_tcp_m'),tcp_m=row.get('tcp_m'))
