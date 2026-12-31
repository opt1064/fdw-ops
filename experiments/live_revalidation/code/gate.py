"""Only consumes messages and contact samples from completed steps. No fault calendar."""
import sys,math
from pathlib import Path
from collections import deque
sys.path.insert(0,str(Path(__file__).resolve().parent/'frozen'))
from controller import Receiver,interlock

def measurement(window):
    return dict(displacements=[s['xyz'] for s in window],directions=[s['axis'] for s in window],
        rail_mean=[sum(s['rails'][i] for s in window)/len(window) for i in range(4)],
        jaw_mean=[sum(s['clamps'][i] for s in window)/len(window) for i in range(4)],
        tool=[s['locks'] for s in window],pad_peak=max(s['pad'] for s in window),
        clearance=min(s['clear'] for s in window),valid=True)

def immediate(s):
    if s is None:return 'no_sample'
    try:
        xyz,axis,r,c=s['xyz'],s['axis'],s['rails'],s['clamps']
        if any(len(v)!=l for v,l in ((xyz,3),(axis,3),(r,4),(c,4))):return 'shape'
        if not all(math.isfinite(x) for x in [*xyz,*axis,*r,*c,s['clear'],s['pad']]):return 'nonfinite'
        if min(*r,*c,s['pad'])<0:return 'range'
        if sum(r[2:])<.01:return 'rear_loss'
        if sum(r[:2])<.01:return 'front_loss'
        if math.hypot(*xyz)>3:return 'position'
        if not .999<math.hypot(*axis)<1.001 or abs(axis[1])<math.cos(math.pi/180):return 'tilt'
        if min(c)<1:return 'clamp'
        if s['pad']>.01 or s['clear']<95:return 'release'
        if s['locks']!=dict(gripper_flange=False,torch_flange=True,torch_rack=False,gripper_rack=True):return 'tool'
    except (ValueError,KeyError,TypeError):return 'invalid_sample'
    return None

def message(key,t,kind,**fields):
    return dict(uid=f'{kind}_{t}',kind=kind,id=key,source='device' if kind=='done' else 'fixture',
                acq=t,created=max(0,t),**fields)

class LiveGuard:
    # Once a move is authorized any subsequent loss freezes target progression.
    # Recovery uses the current attempt and fresh raw samples; no cached start token is replayed.
    def __init__(self,key,policy):
        self.key=key
        self.rid=':'.join(str(key[f]) for f in ['order','part','op','attempt'])
        self.rcv=Receiver('P',key,self.rid,-120,36)
        if policy not in ('P','LIVE'):raise ValueError(policy)
        self.live=policy=='LIVE'
        self.window=deque(maxlen=12)
        self.stable=0
        self.revision=1
        self.last=None
        self.request=None
        self.paused_since=None
        self.abort=False
        self.token_used=False
        self.history=[]
    def log(self,t,event,**kw):
        self.history.append(dict(t=t,event=event,**kw))
    def update(self,t,packet,delivered):
        if self.last is not None and t!=self.last+1:
            self.stable=0
            self.window.clear()
            if self.live and t<=self.last:
                self.abort=True
                self.log(t,'stop',cause='clock_reversal')
        self.last=t
        for e in delivered:
            if e['rx']!=t:raise ValueError('receive tick mismatch')
            if e['kind']=='state' and e['id']!=self.key:
                self.log(t,'ignored_other_attempt')
                continue
            status=self.rcv.ingest(e)
            self.log(t,'network',message=e,status=status)
        if self.live:
            bad='missing_local'
            if isinstance(packet,dict) and packet.get('acq')==t and packet.get('id')==self.key and packet.get('rx')==t and packet.get('valid') is True and packet.get('source')=='fixture':
                bad=immediate(packet.get('sample'))
            if bad:
                if self.stable:
                    self.log(t,'inhibit',cause=bad)
                    self.revision+=1
                self.window.clear()
                self.stable=0
            else:
                self.window.append(packet['sample'])
                self.stable+=1
                if self.stable==12:
                    self.revision+=1
                    self.log(t,'stable_window',rev=self.revision)
                if self.stable>=12:
                    value=measurement(self.window)
                    bad=interlock(value,'WELD')
                    if not self.token_used and t>=0:
                        fresh=message(self.key,t,'state',value=value,rev=self.revision,rx=t)
                        fresh['uid']='local_'+str(t)
                        self.rcv.ingest(fresh)
                else:bad='settling'
        else:
            bad=None
        if t<0:return 'READY','pre',0
        if self.abort:return 'STOP','deadline',0
        if self.request is None and self.rcv.done and not self.rcv.hold_reason(t):
            self.request=t
            self.log(t,'request')
        # A previously validated DONE is retained only for the active immutable attempt.
        if not self.token_used and t>=480:
            self.abort=True
            self.log(t,'stop',cause='revalidation_timeout' if self.live else 'timeout')
            return 'STOP','deadline',0
        if self.paused_since is not None and t-self.paused_since>=480:
            self.abort=True
            self.log(t,'stop',cause='mid_motion_timeout')
            return 'STOP','deadline',0
        if bad and self.token_used:
            if self.paused_since is None:self.paused_since=t
        elif not bad:self.paused_since=None
        if bad:
            return ('RECHECK' if bad=='settling' else 'HOLD'),bad,0
        if self.token_used:return 'MOVE','active',0
        reason=self.rcv.hold_reason(t)
        if reason and reason not in ('no_state','no_result'):
            return 'HOLD',reason,0
        if self.request is None or t<self.request+14 or reason:
            return 'READY','await_start',0
        if self.live and (self.rcv.state['acq']!=t or self.stable<12):
            return 'HOLD','stale',0
        self.token_used=True
        self.rcv.used=True
        self.log(t,'dispatch',rid=self.rid,proof_acq=self.rcv.state['acq'],proof_rev=self.rcv.state['rev'])
        return 'MOVE','admitted',1
