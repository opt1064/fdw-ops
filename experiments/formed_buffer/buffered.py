"""Online finite-lot replanning for the audited longitudinal weld geometry.
The only fault inputs to a live allocation are the alerts already observed.
Retain the original vehicle limits and change only the loaded return geometry.
"""
import json,sys,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'formed_auto'))
import dispatch, runtime12
import buffer_fleet as auto_fleet
from fdw_sim.visualization import auto_line
from fdw_sim.visualization.auto_line import Job, ticks, HZ, other
BUFFER=ticks(2)
ROLL=dispatch.ROLL
OUTAGES={'battery':ticks(60),'robot':ticks(30),'machine':ticks(45)}
# Initial promise from the simulated maintenance channel. Revised at +12 s.
PROMISE={'battery':ticks(48),'robot':ticks(42),'machine':ticks(33)}
UPDATE=ticks(12)
DOCK=ticks(10)
def initial(k,span):
    # The paired sweep scales both the initial maintenance estimate and
    # subsequent update. The controller sees only the current notification.
    return span+(PROMISE[k]-OUTAGES[k])
def roll_window(seq, idx, seen, orders):
    """Reserve one fork using only earlier completed first-pass inspections.

    Estimate the next repair ordinal from observed intervals. A prediction
    can delay a release but never authorize a vehicle or repair operation.
    """
    if idx == 1:
        return -ROLL
    start = phase(seq, f'TUBE_{idx-1:02d}', 'WELD')['begin']
    if idx == 2:
        # Earliest second infeed at 186 s less the roll and settle durations.
        return max(start, ticks(186) - ROLL - BUFFER)
    history = sorted(int(o['part_id'][-2:]) for o in orders
                     if o['tick'] < start and o['attempt'] == 1
                     and o['decision']['verdict'] == 'REWORK')
    if len(history) >= 2:
        spacing = round((history[-1]-history[0])/(len(history)-1))
        if history[-1]+spacing == idx-2:
            target = f'TUBE_{idx-2:02d}'
            observed = next((o for o in orders if o['part_id'] == target
                             and o['attempt'] == 1), None)
            if observed is None:
                raise runtime12.WaitingForCamera
            if observed['decision']['verdict'] == 'REWORK':
                start = max(start, phase(seq, target, 'WELD', 2)['begin'])
            else:
                # A scan is observed at the end of its tick, after forming.
                start = max(start, observed['tick']+1)
    if idx == 10 and 'machine' in seen:
        onset = phase(seq, 'TUBE_07', 'RGB_SCAN', 2)['begin']
        start = max(start, onset+seen['machine'])
    return start


class Planner(dispatch.Continuous):
    def __init__(self,ref,adaptive,seen,observed,live):
        super().__init__(ref,12,auto_line.Policy(dispatch.CREDIT,0),observed)
        route, approach = auto_fleet.repair_routes()
        for name, legs in (('BAY', route), ('ENTER', approach)):
            self.blocks[name] = [('BACK', 'BACK_LOADED', sum(ticks(leg.duration) for leg in legs))]
        # Release the outbound lane after the long reverse and a crossing margin.
        self.cross = sum(ticks(leg.duration) for leg in route[:2]) + ticks(1.7)
        self.adaptive=adaptive
        self.seen=seen
        self.live=live
        self.due={}
        self.promises={}

    def observe(self,job):
        if self.live and (job.part,job.attempt) not in self.observed:
            raise runtime12.WaitingForCamera
        super().observe(job)

    def raw(self,cycle,carrier,now,available,dock,reason,**details):
        part=f'TUBE_{self.stock:02d}'
        start=roll_window(self.seq,self.stock,self.seen,self.orders)
        if self.stock>1:
            available=max(available,start+ROLL+BUFFER)
        self.due[part]=dict(part_id=part,begin=start,end=start+ROLL)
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
                nxt = self.raw(2, "B", ticks(50), entered, depart+DOCK,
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
                if self.adaptive:
                    for q in options:
                        # Sending A back to stock also delays B's trip to the
                        # occupied weld dock. B can bypass a stationary A.
                        promised = when+(self.promises.get('battery',initial('battery',delay)) if down else 0)
                        swap = q['carrier']==current.carrier
                        leave = promised if swap else when
                        grab = max(pick,leave+self.length("BACK_EMPTY") if swap else promised)
                        source = leave + self.length("BACK_STOCK" if swap else "BYPASS")
                        load = max(grab+self.length('PICK')+DOCK,source+self.length('SUPPLY'))
                        q['cost_s'] = round(q['cost_s']-q['load_s']+load/HZ,4)
                        q['load_s'] = load/HZ
                        q['ready_tick'] = leave
                # Minimize projected idle time of the single weld berth first.
                # When tied, balance trips; never wait just to equalize counts.
                for q in options:
                    q['berth_idle_s']=round(max(0,q['load_s']-(pick+self.length("PICK"))/HZ),4)
                    q['imbalance']=abs(self.work[q['outbound']]+1-self.work[q['carrier']])
                best = min(options,key=lambda o:(o['berth_idle_s'],o['load_s'],o['imbalance']))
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
                    nxt = self.raw(current.cycle+1, feed, when, available, depart+DOCK,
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


def plan(ref,adaptive,seen,observed=None,live=False,promises=None):
    c=Planner(ref,adaptive,seen,observed or {},live)
    c.promises=promises or {}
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


def prefix(c,t):
    return ([s for s in c.seq if s['begin']<t],[s for s in c.dispatches if s['tick']<t],
            [f for f in c.due.values() if f['begin']<=t])

def build(ref,faults=None,observed=None,check_routes=True):
    if faults is None:faults=OUTAGES
    seen={}
    old=plan(ref,True,seen,observed)
    records=[]
    for k,span in faults.items():
        t=trigger(old,k)
        if type(span)!=int or span<=UPDATE:raise ValueError('invalid duration')
        seen={**seen,k:span}
        c=plan(ref,True,seen,observed)
        if prefix(old,t)!=prefix(c,t):raise ValueError('replan changed history '+k)
        records.append(incident(old,c,k,t,span))
        old=c
    c=old
    for p,f in c.due.items():
        load=phase(c.seq,p,'INFEED_SETTLE')
        if f['end']>load['begin'] or f['end']-f['begin']!=ROLL:raise ValueError('overlapping fork use')
    audit=auto_fleet.audit(c.seq,ref) if check_routes else {}
    auto_line.check_flow(c.seq,c.orders,c.dispatches,12)
    return dict(sequence=c.seq,orders=c.orders,dispatches=c.dispatches,forming=list(c.due.values()),
                staging=[],fleet=audit,begin=-ROLL,end=max(s['end'] for s in c.seq),hz=HZ,n=12,policy='dynamic',
                scenario='buffer',adaptive=True,faults=records,buffer_ticks=BUFFER)
