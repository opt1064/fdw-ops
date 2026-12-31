"""Audit raw and degraded evidence independently. Never read controller history to choose onset."""
from oracle import (HZ, PLAN, BARRIERS, FAULTS, as_key, kind, boundary, require, close,
                    finite, check_vector, match_subset, acceptable, observation, stats, onset)
import math
from collections import defaultdict
import json
import random


def read_groups(file,partial):
    by_end=defaultdict(list)
    if partial and not file.exists():
        return by_end
    last=-1
    with file.open('rb') as stream:
        for raw in stream:
            if not raw.endswith(b'\n') and partial:
                break
            record=json.loads(raw)
            end=record['tick']
            require(end in {PLAN[n]['end'] for n in BARRIERS},'unknown gate tick')
            require(end>=last,'reversed or interleaved boundary')
            by_end[end].append(record)
            last=end
    return by_end


def packet_stream(s,observed,fault):
    """Generate expected corrupted evidence from the physical sample at acquisition."""
    out=defaultdict(list)
    rng=random.Random(s['end']+823000)
    for t,m in observed.items():
        tag='clean' if t< -7 or t>168 else fault
        if tag=='combined':
            tag='delay' if t<50 else ('drop' if t<110 else 'noise')
        if tag=='drop':
            continue
        rx=t+(18 if tag=='delay' else 0)
        packet=dict(source='fixture',id=as_key(s),acq=t,rx=rx,**m)
        if tag=='noise':
            packet['rear']=max(0.,m['rear']-10.+rng.uniform(-1.5,1.5))
            packet['error']=max(0.,m['error']+3.8+rng.uniform(-.35,.35))
        out[rx].append(packet)
    return out


def independently_score(s,packets,issued,t,policy):
    """First emission from valid evidence. Input timestamps here passed packet integrity checks."""
    seen={}
    fire=None
    prepared=None
    recent={}
    current_run=0
    delivered={}
    for rx in range(-30,t+1):
        if rx>=480:
            break
        if policy=='P' and prepared and rx-prepared[1]>36:
            prepared=None
        for obj in packets.get(rx,[]):
            a=obj['acq']
            if a<=max(seen,default=-1000) or rx-a>36:
                continue
            seen[a]=acceptable(obj,kind(s)=='torch')
            if a==rx:
                recent[rx]=seen[a]
            if prepared is None and rx>=-14 and all(seen.get(j,False) for j in range(a-11,a+1)):
                prepared=(rx,a)
        current_run=current_run+1 if recent.get(rx,False) else 0
        delivered[rx]=current_run
        if rx>=0 and prepared and rx-prepared[0]>=14 and (policy=='P' or current_run>=12):
            fire=(rx,prepared[1] if policy=='P' else rx)
            break
    for e in issued:
        local=e['t']
        expected=('READY' if local<0 else 'GO' if fire and local>=fire[0] else
                  'STOP' if local>=480 else 'HOLD')
        key='state' if policy=='LIVE' else 'p_state'
        require(e[key]==expected,f'{policy} expected {expected} at {local} but got {e[key]}')
        if e['policy']==policy:
            require(e['state']==expected,'actual policy diverged')
            if local<480:
                require(e['streak']==delivered[local],'on-time valid streak mismatch')
            if expected=='GO':
                require(e['proof']==fire[1],'acquisition proof mismatch')
    return fire


def maxdrift(events,key,r=1.):
    q=events[0][key]
    return max(math.dist(q,row[key])*r for row in events)


def check_gate(i,events,window,preceding,partial=False,clean=False):
    s=PLAN[i]
    metadata=boundary(i)
    del metadata['number']
    expected_fault='clean' if clean else FAULTS.get((s['cycle'],s['phase']),'clean')
    policy=events[0]['policy']
    require(policy in ('LIVE','P'),'unknown policy')
    first=events[0]['t']
    require(first==-30,'gate must start at -30')
    observed={}
    for t,e in enumerate(events,-30):
        pos=f'{s["end"]} t={t}'
        match_subset(e,dict(**metadata,t=t,wall=s['end']+t+preceding,policy=policy,fault=expected_fault),pos)
        require(t<=480 and e['arc'] is False,pos+' arc or clock issue')
        for k in ('q','q2','cmd','cmd2'):
            check_vector(e[k],6,k)
        check_vector(e['tcp_m'],3,'tcp')
        if kind(s)=='torch':
            check_vector(e['torch_tcp_m'],3,'torch TCP')
        if t<=0 and window:
            r,w=window[t+30]
            match_subset(e['actual'],w['actual'],pos+' nominal raw')
            match_subset(e,dict(q=r['q_rad'],q2=r['receiver_rad'],tcp_m=r['tcp_m'],
                                torch_tcp_m=r.get('torch_tcp_m')),pos+' robot feedback')
        elif t>0:
            # Geometry must not follow the pipe if the pipe drifts during a hold.
            base=events[30]['actual']
            match_subset(e['actual'],dict(ref=base['ref'],refaxis=base['refaxis']),pos+' fixed reference')
        m=observation(s,e['actual'])
        match_subset(e['truth'],m,pos+' truth')
        observed[t]=m
    received=packet_stream(s,observed,expected_fault)
    pkt=defaultdict(list)
    obs_ok={}
    for e in events:
        t=e['t']
        require(len(received[t])==len(e['packets']),'unexpected count of delivered packets')
        for exp,entry in zip(received[t],e['packets']):
            match_subset(entry,exp,'packet corruption outside specified treatment')
            pkt[t].append(entry)
        obs_ok[t]=any(p['acq']==t and acceptable(p,kind(s)=='torch') for p in e['packets'])
    tmax=events[-1]['t']
    p=independently_score(s,pkt,events,tmax,'P')
    live=independently_score(s,pkt,events,tmax,'LIVE') if policy=='LIVE' else None
    active=live if policy=='LIVE' else p
    require(not active or active[0]==tmax,'repeated dispatch or events after dispatch')
    require(active or partial,'incomplete gate')
    result=dict(fault=expected_fault,policy=policy,state=events[-1]['state'],last_local=tmax,
                rows=len(events),held_observed=max(0,tmax),go_local=(active and active[0]),
                go_step=events[-1]['wall'] if active else None,proof_local=(active and active[1]),
                shadow_P_go_local=(p and p[0]),shadow_P_proof=(p and p[1]),
                total_delivered=sum(len(z) for z in pkt.values()),
                delayed=sum(p['acq']<p['rx'] for z in pkt.values() for p in z),
                absent_at_capture_tick=sum(not any(p['acq']==t for p in pkt.get(t,())) for t in observed),
                on_time_invalid=sum(p['acq']==t and not acceptable(p,kind(s)=='torch') for t,z in pkt.items() for p in z),
                arc_in_hold=sum(bool(e['arc']) for e in events if e['t']>=0 and e['state']=='HOLD'))
    for name,f in [('actual',active),('shadow_P',p)]:
        if f:
            t=f[0]
            result[name+'_physical_ok']=all(acceptable(observed[k],kind(s)=='torch') for k in range(t-11,t+1))
            result[name+'_evidence_ok']=all(obs_ok[k] for k in range(t-11,t+1))
            result[name+'_same_tick_valid']=obs_ok[t]
            result[name+'_proof_age_ticks']=f[0]-f[1]
    if tmax>0:
        run=events[30:]
        cmd=max(maxdrift(run,'cmd'),maxdrift(run,'cmd2'))
        require(cmd<=1e-8,'arm command changed during hold')
        delta=max(max(abs(a-b) for a,b in zip(r[x],r[y]))
                  for r in run for x,y in [('q','cmd'),('q2','cmd2')])
        require(delta<.03,'arm position outside tracking bound')
        tc='torch_tcp_m' if kind(s)=='torch' else 'tcp_m'
        result.update(peak_hold_tcp_mm=maxdrift(run,tc,1000.),tcp_feedback=tc,
                      peak_cmd_step_from_entry_rad=cmd,peak_q_from_entry_rad=maxdrift(run,'q'),
                      peak_q2_from_entry_rad=maxdrift(run,'q2'),max_tracking_joint_rad=delta,
                      hold_checks=len(run),first_restored_tick=next((t for t in range(0,tmax+1)
                             if obs_ok[t] and all(obs_ok[k] for k in range(t,tmax+1))),None),
                      hold_max_pipe_shift_mm=1000*max(math.dist(x['actual']['xyz'],run[0]['actual']['xyz'])
                                                       for x in run))
    full=[dict(truth=m,physical_ok=acceptable(m,kind(s)=='torch')) for m in observed.values()]
    result.update(stats(full))
    return result


def check_handoffs(stem,groups,windows,partial,baseline,clean):
    data=[]
    preceding=0
    for i in BARRIERS:
        s=PLAN[i]
        tick=s['end']
        row=boundary(i)
        window=windows.get(i)
        if window:
            row.update(stats([j for _,j in window]))
        records=groups.get(tick,[])
        if not baseline and records:
            row.update(check_gate(i,records,window,preceding,partial,clean))
            row['nominal_joined']=bool(window)
            preceding+=row['held_observed']
        elif baseline and window:
            row.update(go_local=0,go_step=tick,held_observed=0,state='archived',fault=None)
        else:
            require(partial,'missing boundary at '+str(tick))
            row.update(state='missing')
        if row.get('go_step') is not None and window:
            anchor=dict(window[-1][0])
            if records:
                last=records[-1]
                anchor.update(q_rad=last['q'],receiver_rad=last['q2'],tcp_m=last['tcp_m'],
                              torch_tcp_m=last.get('torch_tcp_m'))
            row.update(onset(stem,i,anchor,row['go_step'],partial))
        data.append(row)
    return data
