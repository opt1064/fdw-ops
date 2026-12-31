"""Online finite-lot replanning for the audited longitudinal weld geometry.
The only fault inputs to a live allocation are the alerts already observed.
No changes to the nominal robot trajectories or any loaded drive duration.
"""
import json,sys,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'formed_auto'))
import dispatch, runtime12
from fdw_sim.visualization import auto_fleet, auto_line
from fdw_sim.visualization.auto_line import Job, ticks, HZ, other
BUFFER=ticks(2)
ROLL=dispatch.ROLL
OUTAGES={'battery':ticks(60),'robot':ticks(30),'machine':ticks(45)}
SCENARIOS={'clean':(False,{}),'jit':(True,{}),'baseline':(False,OUTAGES),'recovery':(True,OUTAGES)}
for kind,v in OUTAGES.items():
    for label in ('baseline','recovery'):
        SCENARIOS[kind+'_'+label]=(label=='recovery',{kind:v})


class Planner(dispatch.Continuous):
    def __init__(self,ref,adaptive,seen,observed,live):
        super().__init__(ref,12,auto_line.Policy(dispatch.CREDIT,dispatch.BALANCE),observed)
        self.adaptive=adaptive
        self.seen=seen
        self.live=live
        self.due={}

    def observe(self,job):
        if self.live and (job.part,job.attempt) not in self.observed:
            raise runtime12.WaitingForCamera
        super().observe(job)

    def raw(self,cycle,carrier,now,available,dock,reason,**details):
        part=f'TUBE_{self.stock:02d}'
        future=max(now+self.length("INDEX"),available,dock-self.length('SUPPLY'))
        # For 07 the stop occurs after rolling has begun. The incoming pipe
        # must wait on its fork and its start cannot move in retrospect.
        if self.stock==7 and 'robot' in self.seen:
            release=next(s['end'] for s in self.seq if s['part_id']=='TUBE_06' and s['phase']=='UNCLAMP')
            original_pick=max(release,max((s['end'] for s in self.seq if s['phase']=='BACK_EMPTY' and s['end']>now),default=0))
            future=max(now+self.length('INDEX'),available,original_pick+self.length("PICK")+ticks(11)-self.length('SUPPLY'))
        # Latest feasible start at the planned transfer time, allowing for a
        # measured 120 Hz fork-settling window. Stock 01 is the common origin.
        if self.stock==1:
            start=-ROLL
        elif self.adaptive:
            start=future-ROLL-BUFFER
        else:
            weld=[s for s in self.seq if s['phase']=='WELD' and s['attempt']==1][-1]
            start=weld['begin']-(396 if self.stock==2 else 336)
        if self.stock==10 and 'machine' in self.seen:
            onset=next(s['begin'] for s in self.seq if s['part_id']=='TUBE_07' and s['attempt']==2 and s['phase']=='RGB_SCAN')
            start=max(start,onset+self.seen['machine'])
            available=max(available,start+ROLL+BUFFER)
        self.due[part]=dict(part_id=part,begin=start,end=start+ROLL)
        if self.adaptive and self.stock>1 and start<now:
            raise ValueError(f'speculative forming for {part}')
        return super().raw(cycle,carrier,now,available,dock,reason,**details)

    # Port of auto_line.Line.schedule at 8265e00 with availability-aware
    # source and dock reservations. Non-fault orders use the original rules.
    def schedule(self):
        current = self.raw(1, "A", 0, 0, 0, "공급대에서 대기 중인 A에 첫 작업 배정")
        prev = None
        while current:
            if current.cycle > 2*self.n:
                raise ValueError("cycle guard")
            pick = self.emit(current, current.load, "LOAD", "COUPLE", "TRACE", "RETURN", "RELEASE")
            depart = pick + self.length("PICK")
            nxt = None
            if prev is None:
                self.deliver(current, pick, depart, "A", current.load, "용접 도크에 있는 A가 검사대로 이송")
                entered = self.emit(Job(2, 1, 2, "B"), ticks(50), "ENTER_STOCK")
                nxt = self.raw(2, "B", ticks(50), entered, depart+ticks(11),
                               "A는 검사 이송 예정 · B를 공급대로 호출")
            else:
                # Only this previous scan is known. The current pipe has no
                # disposition until the following iteration or final drain.
                self.observe(prev)
                when = prev.scan
                if (prev.carrier == current.carrier
                        or not current.load+self.length("LOAD") <= when <= pick):
                    raise ValueError("invalid handoff window")
                remaining = self.stock <= self.n
                # Dispatch only after an actual scan. Quotes use service times and
                # now-known availability; a docked vehicle is not a spare berth.
                down = prev.part=='TUBE_02' and prev.attempt==1 and 'battery' in self.seen
                delay = self.seen.get('battery',0) if down else 0
                available_A = when + delay
                options = self.bids(current, prev, pick)
                if down and self.adaptive:
                    for q in options:
                        # Sending A back to stock also delays B's trip to the
                        # occupied weld dock. B can bypass a stationary A.
                        leave = available_A if q['carrier']=='A' else when
                        grab = max(pick,leave+self.length("BACK_EMPTY") if q['carrier']=='A' else available_A)
                        source = leave + self.length("BACK_STOCK" if q['carrier']=='A' else "BYPASS")
                        load = max(grab+self.length('PICK')+ticks(11),source+self.length('SUPPLY'))
                        q['cost_s'] = round(q['cost_s']-q['load_s']+load/HZ,4)
                        q['load_s'] = load/HZ
                        q['ready_tick'] = leave
                best = min(options, key=lambda o: (o["cost_s"], o["load_s"]))
                earliest = min(o["load_s"] for o in options)
                priority = False
                if self.repair:
                    ready = self.repair_ready(prev)
                    repair_slot = (ready+self.length("BAY", "ENTER"))/HZ
                    age = max(0, when-self.repair.sorted_at)/HZ
                    credit = self.policy.repair_credit_s+age
                    loss = round(max(0., repair_slot-earliest), 3)
                    priority = not remaining or loss <= credit
                if priority:
                    reason = ("신규 투입 완료 · 잔여 재용접 처리" if not remaining else
                              f"예상 지연 {loss:.1f}초 ≤ 재용접 우선 한도 {credit:.0f}초")
                    nxt = self.reload(prev, current.cycle+1, reason, bids=options,
                                      credit_s=credit, slot_loss_s=loss, age_s=age)
                    depart = max(depart, ready+self.cross)
                    self.deliver(current, pick, depart, current.carrier, pick,
                                 "회송차가 교차로를 통과하면 검사대로 출발")
                elif remaining:
                    self.emit(prev, prev.sorted_at, "RESET")
                    feed = best["carrier"]
                    if feed == current.carrier:
                        available = self.emit(current, available_A, "BACK_STOCK")
                        pick = max(pick, self.emit(prev, available_A, "BACK_EMPTY"))
                        depart = pick+self.length("PICK")
                        reason = "빈차 두 대를 동시 복귀시켜 다음 용접 대기 단축"
                    else:
                        available = self.emit(prev, when, "BYPASS")
                        pick = max(pick,available_A)
                        reason = "용접 도크는 유지하고 검사대 빈차를 공급대로 배차"
                    if down:
                        reason = 'A 배터리 부족 · B가 우회 공급, A는 복구 후 검사 이송' if feed=='B' else 'A 가용 복귀까지 기존 배정 보류'
                    if current.part=='TUBE_06' and current.attempt==1 and 'robot' in self.seen:
                        # The stop arrives after the earlier decisions. Keep
                        # vehicles and already launched sheets in place.
                        release = next(s['end'] for s in self.seq if s['cycle']==current.cycle and s['phase']=='UNCLAMP')
                        pick = max(pick,release+self.seen['robot'])
                    if self.repair:
                        reason = f"신규 우선 · 재용접 지연 비용 {loss:.1f}초, 한도 {credit:.0f}초"
                    depart=pick+self.length("PICK")
                    nxt = self.raw(current.cycle+1, feed, when, available, depart+ticks(11),
                                   reason, bids=options, deferred=self.repair.part if self.repair else None)
                    self.deliver(current, pick, depart, other(feed), pick,
                                 "공급 배정 차량을 제외한 도크 가용 차량")
                else:
                    self.emit(prev, prev.sorted_at, "RESET")
                    # Clear the receiver before the final handoff.
                    self.emit(prev, when, "BYPASS")
                    self.deliver(current, pick, depart, current.carrier, pick,
                                 "마지막 공정 이송 · 검사대 빈차 복귀")
            if not nxt:
                self.observe(current)
                if self.repair:
                    nxt = self.reload(current, current.cycle+1, "신규 투입 완료 · 마지막 재용접 회송")
                    # Single-pipe tail, no concurrent feed or receiver reset.
                    pick = self.emit(nxt, nxt.load, "LOAD", "COUPLE", "TRACE", "RETURN", "RELEASE")
                    self.deliver(nxt, pick, pick+self.length("PICK"), nxt.carrier, nxt.load,
                                 "재용접 완료 후 최종 검사")
                    self.observe(nxt)
                    nxt = None
            prev, current = current, nxt
        self.seq.sort(key=lambda s: s["begin"])
        self.dispatches.sort(key=lambda d: d["tick"])
        return self.seq, self.orders, self.dispatches


def plan(ref,adaptive,seen,observed=None,live=False):
    c=Planner(ref,adaptive,seen,observed or {},live)
    try:c.schedule()
    except runtime12.WaitingForCamera:
        if not live:raise
    for s in c.seq:
        if s['group']=='INDEX':
            idx=int(s['part_id'][-2:])
            # Index after the preceding supply. Keep prior indexing times
            # for the existing policy and for the machine outage comparator.
            weld=next(x for x in c.seq if x['part_id']==f'TUBE_{idx-1:02d}' and x['phase']=='WELD' and x['attempt']==1)
            start=weld['begin']-(1356 if idx==2 else 1584)
            s.update(begin=start,end=start+600)
    c.seq.sort(key=lambda s:s['begin'])
    c.dispatches.sort(key=lambda r:r['tick'])
    return c


def phase(seq,part,name,attempt=1):
    x,=[s for s in seq if s['phase']==name and s['part_id']==part and s['attempt']==attempt]
    return x


def incident(old,c,k,t,span):
    p,resource={'battery':('TUBE_03','A'),'robot':('TUBE_06','weld_robot'),'machine':('TUBE_10','forming')}[k]
    def target(q):
        if k=='machine':return q.due[p]
        return phase(q.seq,p,'INFEED_SETTLE' if k=='battery' else 'PICK_APPROACH')
    a,b=target(old),target(c)
    resume=phase(c.seq,'TUBE_01','PICK_APPROACH',2)['begin'] if k=='battery' and b['carrier']=='B' else b['begin']
    if k=='battery' and b['carrier']=='A':
        resume=next(s['begin'] for s in c.seq if s['carrier']=='A' and s['phase']=='BACK_STOCK' and s['begin']>=t)
    return dict(kind=k,resource=resource,part_id=p,begin=t,end=t+span,before=a['begin'],after=b['begin'],
                from_carrier=a.get('carrier'),to_carrier=b.get('carrier'),resume=resume)


def trigger(c,k):
    if k=='battery':return phase(c.seq,'TUBE_02','RGB_SCAN')['end']
    if k=='robot':return phase(c.seq,'TUBE_06','UNCLAMP')['end']
    return phase(c.seq,'TUBE_07','RGB_SCAN',2)['begin']


def build(ref,case='recovery',observed=None):
    adaptive,faults=SCENARIOS[case]
    seen={}
    old=plan(ref,adaptive,seen,observed)
    records=[]
    for k,span in faults.items():
        t=trigger(old,k)
        seen={**seen,k:span}
        c=plan(ref,adaptive,seen,observed)
        def past(x):
            return ([s for s in x.seq if s['begin']<t],[s for s in x.dispatches if s['tick']<t],
                    [f for f in x.due.values() if f['begin']<t])
        if past(old)!=past(c):raise ValueError('replan changed history '+k)
        records.append(incident(old,c,k,t,span))
        old=c
    c=old
    for p,f in c.due.items():
        load=phase(c.seq,p,'INFEED_SETTLE')
        if f['end']>load['begin'] or f['end']-f['begin']!=ROLL:raise ValueError('overlapping fork use')
    audit=auto_fleet.audit(c.seq,ref)
    auto_line.check_flow(c.seq,c.orders,c.dispatches,12)
    return dict(sequence=c.seq,orders=c.orders,dispatches=c.dispatches,forming=list(c.due.values()),
                staging=[],fleet=audit,begin=-ROLL,end=max(s['end'] for s in c.seq),hz=HZ,n=12,policy='dynamic',
                scenario=case,adaptive=adaptive,faults=records,buffer_ticks=BUFFER if adaptive else None)


def generate(ref,out,observed):
    out.mkdir(parents=True,exist_ok=True)
    for case in SCENARIOS:
        d=build(ref,case,observed)
        (out/(case+'.json')).write_bytes(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1).encode())
        print(case,(d['end']-d['begin'])/120,d['faults'])
