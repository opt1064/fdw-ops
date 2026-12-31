"""Shared admission logic. No process calendar, injected fault tags or oracle data."""
from collections import deque
import math
import statistics

def sane(p):
    try:
        return all(math.isfinite(p[k]) and p[k]>=0 for k in ('front','rear','error','tilt','pad')) and (p['clamp'] is None or (math.isfinite(p['clamp']) and p['clamp']>=0))
    except (KeyError,TypeError,OverflowError,ValueError):return False

def valid(p):
    return (sane(p) and min(p['front'],p['rear'])>=.01 and p['error']<=3 and p['tilt']<=1 and
        p['pad']<=.01 and (p['clamp'] is None or p['clamp']>=1) and p.get('locked') is True)

class Guard:
    """One instance per phase result, owned by the current line attempt."""
    def __init__(self,policy,key):
        assert policy in ('P','LIVE')
        self.policy=policy
        self.key=key
        self.pending=None
        self.proof=None
        self.last=None
        self.high=-10**9
        self.count=0
        self.live_count=0
        self.terminal=None
    def update(self,t,packets):
        if self.terminal:return self.terminal
        if self.last is not None and t<=self.last:
            self.terminal='STOP'
            return 'STOP'
        if self.last is not None and t!=self.last+1:self.live_count=0
        self.last=t
        if t>=480:
            self.terminal='STOP'
            return 'STOP'
        if self.policy=='P' and self.proof is not None and t-self.proof>36:
            self.pending=self.proof=None
        current=False
        for p in packets:
            if not isinstance(p,dict) or p.get('source')!='fixture' or p.get('id')!=self.key or p.get('rx')!=t:continue
            a=p.get('acq')
            if type(a) is not int or not (-30<=a<=t and t-a<=36 and a>self.high):continue
            if a!=self.high+1:self.count=0
            self.high=a
            ok=valid(p)
            self.count=self.count+1 if ok else 0
            current=current or (a==t and ok)
            if self.count>=12 and self.pending is None and t>=-14:
                self.pending=t
                self.proof=a
        self.live_count=self.live_count+1 if current else 0
        if t<0:return 'READY'
        if self.pending is None or t<self.pending+14:return 'HOLD'
        if self.policy=='LIVE':
            if self.live_count<12:return 'HOLD'
            self.proof=t
        self.terminal='GO'
        return 'GO'
