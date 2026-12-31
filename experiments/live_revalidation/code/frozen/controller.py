"""Pure receiver. Only accepts an identity, a clock, and delivered observations."""
import math
from common import P

def interlock(v,op):
    if v.get('valid') is not True:return 'invalid_measurement'
    for name in ('displacements','directions'):
        if len(v[name])!=P['window_ticks']:return 'bad_window'
        if not all(len(d)==3 and all(math.isfinite(i) for i in d) for d in v[name]):return 'bad_values'
    if len(v['rail_mean'])!=4 or not all(math.isfinite(n) and n>=0 for n in v['rail_mean']):return 'bad_rail'
    if op=='WELD' and (len(v['tool'])!=P['window_ticks'] or len(v['jaw_mean'])!=4 or
                        not all(math.isfinite(n) and n>=0 for n in v['jaw_mean'])):return 'bad_tool'
    if not all(math.hypot(*d)<=P['critical_pose_mm'] for d in v['displacements']):return 'position'
    for a in v['directions']:
        if not abs(a[int(op!='SHIP')])>=math.cos(math.radians(P['max_axis_deg']))*math.hypot(*a)>0:
            return 'alignment'
    forces=v['rail_mean']
    if not min(sum(forces[:2]),sum(forces[2:]))>=P['min_support_n']:return 'support'
    if op=='SEAT':return None
    if not v['pad_peak']<=P['max_pad_n'] or not v['clearance']>=P['tcp_clear_mm']:return 'release'
    if op=='WELD':
        if not min(v['jaw_mean'])>=P['min_each_clamp_n']:return 'clamp'
        if not all(l['torch_flange'] and l['gripper_rack'] and not l['torch_rack'] and not l['gripper_flange']
                   for l in v['tool']):return 'tool'
    return None

def scan_gate(scan,bound,key,start,t,ablation=None):
    v=scan['value']
    f=v['frames']
    if len(f)!=180 or [o['sector'] for o in f]!=list(range(180)) or not v['closure']:
        return 'coverage'
    if any(not 0<=o['px']<=34 for o in f):return 'bad_width'
    gap=sum(o['px']<10 for o in f)
    if 1.-gap*(math.tau*52.5/180)/40<P['min_quality']:return 'bead'
    if bound:
        if scan['source']!='camera_A' or scan['id']!=key:return 'scan_source'
        if any(o['source']!='camera_A' or (ablation!='no_id' and o['id']!=key) for o in f):return 'frame_source'
        if ablation=='no_time':return None
        if not all(start<=o['acq']<=o['created']<=o['delivered']<=scan['rx']<=t
                   and t-o['acq']<=P['sweep_ttl'] for o in f):return 'frame_age'
        ticks=[o['acq'] for o in f]
        if any(a>=b for a,b in zip(ticks,ticks[1:]+[v['closure_tick']])):return 'scan_order'
        if not v['closure_tick']==scan['acq']<=scan['created']<=scan['rx']:return 'scan_clock'
    return None

class Receiver:
    def __init__(self,method,key,rid,start,ttl):
        self.method,self.key,self.rid,self.start,self.ttl=method,key,rid,start,ttl
        self.done=self.state=self.scan=None
        self.seen=set()
        if method not in ('B0','B1','P','no_id','no_time'):raise ValueError('unknown policy')
        self.bound=method not in ('B0','B1')
        self.used=False
    def ingest(self,e):
        if e['uid'] in self.seen:return 'duplicate'
        self.seen.add(e['uid'])
        if e['kind']=='done':
            if e['value']!='DONE':return 'not_done'
            if self.method!='B0' and (e['id']!=self.key or e['result']!=self.rid or e['source']!='device'):
                return 'wrong_result'
            if self.bound and not self.start<=e['acq']<=e['created']<=e['rx']:return 'result_clock'
            self.done=e
        elif e['kind']=='state':
            if self.bound and self.state and e['rev']<self.state['rev']:return 'superseded'
            self.state=e
        elif e['kind']=='scan':self.scan=e
        return 'received'
    def hold_reason(self,t):
        try:return self._reason(t)
        except (TypeError,KeyError,ValueError,IndexError,OverflowError):return 'invalid_payload'
    def _reason(self,t):
        if self.used:return 'consumed'
        if not self.done:return 'no_result'
        if self.method=='B0':return None
        if not self.state:return 'no_state'
        s=self.state
        if self.bound:
            if s['source']!='fixture' or s['id']!=self.key:return 'state_source'
            if not (self.start<=s['acq']<=s['created']<=s['rx']<=t<=s['acq']+self.ttl):
                return 'state_age'
        reason=interlock(s['value'],self.key['op'])
        if reason:return reason
        if self.key['op']=='SHIP':
            if not self.scan:return 'no_scan'
            return scan_gate(self.scan,self.bound,self.key,self.start,t,self.method)
        return None
