"""Dispatch only scanned dependencies. Update active motion tables at alarms."""
from collections import defaultdict
import math
import numpy as np
import buffer_runtime as rt
import buffered as sc


def key(s):
    return tuple(s[k] for k in ('cycle','group','phase','carrier','part_id','attempt','begin'))


class Control(rt.Controller):
    def __init__(self,ref,d,report):
        self.source=ref
        self.seen={}
        self.promises={}
        self.updates=report['forecast_updates']=[]
        self.alerts=report['recovery']=[]
        self.block=None
        self.index={key(s):i for i,s in enumerate(rt.physical(d))}
        if len(self.index)!=len(d['sequence']):raise ValueError('ambiguous segment')
        super().__init__(ref,d,report)
        self.publish(sc.plan(ref,True,{}))

    def publish(self,c):
        self.forecast=c
        self.route=rt.physical(dict(sequence=c.seq))
        self.starts=defaultdict(list)
        for s in self.route:self.starts[s['begin']].append(s)
        self.windows=[(w['begin'],w['end']) for w in c.due.values()]
        self.formticks={a+round(j*(b-a)/220):(i,j) for i,(a,b) in enumerate(self.windows) if i for j in range(221)}
        self.next_alert={sc.trigger(c,k):k for k in sc.OUTAGES if k not in self.seen}

    def refresh(self):
        live=self.live=sc.plan(self.ref,True,self.seen,self.observed,True,self.promises)
        if len(live.orders)!=len(self.observed) or any(x['source']!='observed' for x in live.orders):
            raise ValueError('missing live scan')
        self.ready=live.dispatches
        self.grants={key(s) for s in live.seq}

    def segments(self,t,plan):
        for row in self.starts.get(t,()):
            n=self.index[key(row)]
            if row!=plan[n] or (row['group']!='INDEX' and key(row) not in self.grants):
                raise ValueError(f'unconfirmed segment {t} {row}')
            yield n

    def forming(self,t,parts,log=None):
        blank=self.formticks.get(t)
        if blank and blank[1]==0:
            p=parts[blank[0]]
            # Rolling is separate from transport. Permit a fresh blank to
            # occupy the empty fork once the preceding fresh welding slot
            # has been authorized. Never use an unobserved scan to dispatch.
            expected=sc.roll_window(self.live.seq,blank[0]+1,self.seen,self.live.orders)
            if t!=expected or self.block and self.block['kind']=='machine':
                raise ValueError('forming permission denied '+p)
            if log:log.event('FORMING_GRANTED',part=p,tick=t,predecessor=parts[blank[0]-1])
        return blank

    def detect(self,t,log,w,fleet,survey):
        k=self.next_alert.get(t)
        if k is None:return
        if self.block or (k=='battery' and ('TUBE_02',1) not in self.observed):
            raise ValueError('invalid trigger')
        span=self.promises[k]=sc.PROMISE[k]
        if k=='battery':
            soc=14
            if soc>=20:return
        self.seen[k]=span
        expected=self.d['faults'][len(self.alerts)]
        meta=dict(resource=expected['resource'],fault=k,part_id=expected['part_id'])
        log.event('FAULT_DETECTED',tick=t,**meta,soc_pct=14 if k=='battery' else None)
        self.pre_alarm=self.forecast
        updated=sc.plan(self.source,True,self.seen,self.observed,promises=self.promises)
        f=sc.incident(self.forecast,updated,k,t,span)
        if any(f[n]!=expected[n] for n in ('begin','resource','part_id','kind')) or self.issued!=[s for s in updated.dispatches if s['tick']<t]:
            raise ValueError('revision outside validated routes')
        previous=self.forecast
        if ([s for s in previous.seq if s['begin']<t]!=[s for s in updated.seq if s['begin']<t] or
                [v for v in previous.due.values() if v['begin']<=t]!=[v for v in updated.due.values() if v['begin']<=t]):
            raise ValueError('changed executed prefix')
        self.publish(updated)
        self.refresh()
        if fleet is not None:
            revised=rt.Fleet(survey,self.route).tracks
            for name in ('A','B'):
                if not np.array_equal(revised[name][:t+1],fleet.tracks[name][:t+1]):raise ValueError('carrier discontinuity')
            fleet.tracks=revised
        self.block=dict(**f,held_ticks=0)
        self.alerts.append(self.block)
        self.anchor=w
        log.event('REPLANNED',tick=t,**meta,**{a:b for a,b in f.items() if a not in ('kind','resource','part_id')})
        print('[REPLAN]',f,flush=True)

    def revise(self,t,log,fleet,survey):
        old=self.block
        k=old['kind']
        # Model a status update from the simulated maintenance channel.
        # The new end time is unavailable to the dispatcher until this tick.
        span=sc.OUTAGES[k]
        self.seen[k]=span
        c=sc.plan(self.source,True,self.seen,self.observed,promises=self.promises)
        if sc.prefix(self.forecast,t)!=sc.prefix(c,t):
            raise ValueError('revised ETA changes a committed action')
        f=sc.incident(self.pre_alarm,c,k,old['begin'],span)
        if f!=self.d['faults'][len(self.alerts)-1]:raise ValueError('update outside verified envelope')
        record=dict(tick=t,fault=k,old_end=old['end'],**{a:b for a,b in f.items() if a!='kind'})
        self.publish(c)
        self.refresh()
        if fleet is not None:
            revised=rt.Fleet(survey,self.route).tracks
            for name in ('A','B'):
                if not np.array_equal(revised[name][:t+1],fleet.tracks[name][:t+1]):raise ValueError('carrier discontinuity')
            fleet.tracks=revised
        old.update(f)
        self.updates.append(record)
        log.event('FORECAST_UPDATED',**record)
        print('[ETA]',record,flush=True)

    def verify(self,t,log,w,fleet=None,survey=None):
        f=self.block
        if not f:return
        k=f['kind']
        if t==f['begin']+sc.UPDATE:self.revise(t,log,fleet,survey)
        if k=='battery':
            if math.dist(self.anchor['carriers'][0],w['carriers'][0])>.0001:
                raise ValueError('low battery vehicle moved')
        elif k=='robot':
            tube=w['tubes'][f['part_id']]
            if tube['kind']!='jig' or min(sum(tube['support_n'][:2]),sum(tube['support_n'][2:]))<.01 or max(abs(a-b) for a,b in zip(self.anchor['q_rad'],w['q_rad']))>.001:
                raise ValueError('unsupported robot stop')
        elif w['tubes'][f['part_id']]['kind']!='pending' or t<f['end'] and t in self.formticks:
            raise ValueError('premature forming')
        f['held_ticks']+=1
        if t==f['end']:
            if t!=f['resume'] or f['held_ticks']!=t-f['begin']:raise ValueError('not ready')
            meta=dict(resource=f['resource'],part_id=f['part_id'],fault=k)
            log.event('RESOURCE_READY',tick=t,**meta,soc_pct=80 if k=='battery' else None)
            log.event('RESUMED',tick=t,**meta)
            self.block=None
            print('[READY]',t,k,flush=True)

    def finish(self,*args):
        if self.block or len(self.updates)!=3 or self.seen!=sc.OUTAGES:raise ValueError('unresolved faults')
        return super().finish(*args)
