"""Independent event log audit and paired accounting for formed plates.

Use integer ticks throughout. Intervals are [begin, end), with the first
forming operation starting at -3312. No scheduler or simulator imports.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HZ = 120
START = -3312
RESOURCE = dict(forming="성형 셀", feeder="공급 장치", weld_robot="용접 로봇",
                inspection_robot="검사 로봇", A="AMR A", B="AMR B", arc="아크", camera="검사 카메라")
STAGE = dict(raw="성형 투입 전", infeed="공급·도킹", weld="용접", outbound="검사 이송",
             inspection="검사대 안착", scan="촬영", sorting="자동 분류", rework="재용접 회송")
# A complete sequence of milestones for one pass, independent of the optimizer.
PHASES = {
    'SUPPLY': 'INFEED_SETTLE INFEED_EXTEND INFEED_LOWER INFEED_RETRACT SUPPLY_TRANSPORT SUPPLY_DOCK',
    'LOAD': 'APPROACH_OPEN SETTLE_ON_SUPPORT CLOSE_CONTACT LIFT CLEAR_BENCH CARRY HOLD_ABOVE_JIG LOWER OPEN_RELEASE REST_ON_JIG RETRACT_OPEN',
    'COUPLE': 'CLAMP_CLOSE CLAMP_HOLD TO_GRIPPER_RACK DOCK_GRIPPER RELEASE_GRIPPER CLEAR_GRIPPER TO_TORCH DOCK_TORCH LOCK_TORCH LIFT_TORCH VERIFY_TORCH',
    'TRACE': 'CLEAR_RACK ABOVE_SEAM APPROACH PREFLOW WELD POSTFLOW RETRACT',
    'RETURN': 'LEAVE_SEAM OVER_RACK ALIGN_TORCH PARK_TORCH RELEASE_TORCH BACK_OFF OVER_GRIPPER ENGAGE_GRIPPER LOCK_GRIPPER EXTRACT RETURN_TO_PIPE',
    'RELEASE': 'UNCLAMP',
    'DELIVER': 'PICK_APPROACH PICK_CLOSE PICK_LIFT TO_AMR AMR_LOWER AMR_OPEN AMR_CLEAR TRANSPORT UNLOAD_APPROACH UNLOAD_CLOSE UNLOAD_LIFT TO_INSPECTION INSPECT_LOWER INSPECT_OPEN INSPECT_CLEAR',
    'CLEAR': 'WRIST_RESET',
    'VISION': 'RGB_SCAN',
    'SORT': 'APPROACH_OPEN SETTLE_ON_SUPPORT CLOSE_CONTACT LIFT CLEAR_BENCH CARRY HOLD_ABOVE_JIG LOWER OPEN_RELEASE REST_ON_JIG RETRACT_OPEN',
    'RELOAD': 'WRIST_RESTORE PICK_APPROACH PICK_CLOSE PICK_LIFT TO_AMR AMR_LOWER AMR_OPEN AMR_CLEAR',
}
EMPTY = ('ENTER_STOCK', 'BACK_EMPTY', 'BACK_STOCK', 'BYPASS_STOCK')
SETTLE = ('SETTLE_ON_SUPPORT', 'REST_ON_JIG', 'HOLD_ABOVE_JIG')
FIXTURE = ('CLAMP_CLOSE', 'CLAMP_HOLD', 'UNCLAMP', 'VERIFY_TORCH', 'PREFLOW', 'POSTFLOW')


def require(test, message):
    if not test:
        raise ValueError(message)


def key(row):
    return row['part_id'], row['attempt']


def interval(row):
    a, b = row['begin'], row['end']
    require(type(a) is int and type(b) is int and START <= a < b, 'invalid event clock')
    return a, b


def split(rows, holds):
    # A composite supply move can include a long stationary reservation.
    planned = {}
    depart = {key(r):r['begin'] for r in rows if r['phase']=='TRANSPORT'}
    for h in holds:
        require(h['part_id'] not in planned, 'duplicate staging window')
        planned[h['part_id']] = interval(h)
    for r in rows:
        a, b = interval(r)
        p = r['part_id']
        if 'motion_end' in r:
            require((r['group'],r['phase'])==('DELIVER','AMR_CLEAR') and
                    a<r['motion_end']<b and b == depart.get(key(r)), 'unsupported hold extension')
            r=dict(r,end=r['motion_end'])
            # The physical loop checks the load until departure while no arm motion occurs.
            # The gap becomes outbound queue and a HELD_LOAD reservation below.
        if r['phase'] == 'SUPPLY_TRANSPORT' and p in planned:
            c, d = planned.pop(p)
            require(a < c < d < b and b-a==6864 and c-a==3096 and d-c==3180, 'incorrect staging window')
            yield dict(r, end=c)
            yield dict(r, phase='STAGED', begin=c, end=d)
            yield dict(r, phase='FINAL_APPROACH', begin=d)
        else:
            require(r['phase'] != 'SUPPLY_TRANSPORT' or b-a == 3396, 'missing staging record or nonstandard drive')
            yield r
    require(not planned, 'unmatched staging window')


def allocate(book, r):
    """Allocate all occupied equipment. Return the stage charged for an upstream gap."""
    g, p, v = r['group'], r['phase'], r.get('carrier')
    def reserve(name, active=True):
        book[name].append((r['begin'], r['end'], p, active))
    require(v in ('A','B') if g in ('SUPPLY','LOAD','BACK','DELIVER','RELOAD') else v is None,
            'carrier assignment mismatch')
    if g == 'INDEX':
        require(p == 'INDEX_BANK', 'invalid index')
        reserve('feeder')
    elif g == 'SUPPLY':
        if p.startswith('INFEED_'):
            reserve('feeder', p != 'INFEED_SETTLE')
        reserve(v, p in ('SUPPLY_TRANSPORT', 'FINAL_APPROACH'))
        return 'infeed'
    elif g in ('LOAD', 'COUPLE', 'TRACE', 'RETURN', 'RELEASE'):
        if g == 'LOAD':
            reserve(v, False)
        reserve('weld_robot', p not in SETTLE + FIXTURE)
        if p == 'WELD':
            reserve('arc')
        return 'weld'
    elif g == 'DELIVER':
        reserve(v, p == 'TRANSPORT')
        if p.startswith(('UNLOAD_', 'INSPECT_')) or p == 'TO_INSPECTION':
            reserve('inspection_robot')
            return 'inspection'
        if p != 'TRANSPORT':
            reserve('weld_robot')
        return 'outbound'
    elif g in ('CLEAR', 'VISION', 'SORT', 'RESET', 'RELOAD'):
        reserve('inspection_robot', g != 'VISION' and p not in SETTLE)
        if g == 'VISION':
            reserve('camera')
        if g == 'RELOAD':
            reserve(v, False)
        if g == 'RESET' and p != 'SEEK_REWELD':
            require(p in ('EMPTY_TO_SEAT','WRIST_RESTORE','EMPTY_TO_DOCK'), 'unknown reset')
            return None
        return {'CLEAR':'inspection', 'VISION':'scan', 'SORT':'sorting',
                'RESET':'rework', 'RELOAD':'rework'}[g]
    elif g == 'BACK':
        require(p in (*EMPTY, 'BACK_LOADED'), 'unknown return')
        reserve(v)
        return 'rework' if p == 'BACK_LOADED' else None
    else:
        raise ValueError('invalid operation '+g)


def usage(entries, stop, name):
    start = START
    active, held = Counter(), Counter()
    for a,b,phase,busy in sorted(entries):
        require(start <= a < b <= stop, f'conflict on {name} at {a}')
        (active if busy else held)[phase] += b-a
        start = b
    work, blocked = sum(active.values()), sum(held.values())
    duration = stop-START
    return dict(busy_s=work/HZ, blocked_s=blocked/HZ, idle_s=(duration-work-blocked)/HZ,
                occupied_s=(work+blocked)/HZ, utilization_pct=100*work/duration,
                occupancy_pct=100*(work+blocked)/duration,
                busy_by_phase_s={k:v/HZ for k,v in active.items()},
                blocked_by_phase_s={k:v/HZ for k,v in held.items()})


def check_phases(rows, n, repair):
    observed = [(r['group'],r['phase']) for _,r in rows]
    expected = []
    for group, ops in PHASES.items():
        if group == 'SUPPLY' and n > 1:
            continue
        if group == 'RELOAD':
            if not repair:
                break
            if ('RESET','SEEK_REWELD') in observed:
                expected.append(('RESET','SEEK_REWELD'))
        for phase in ops.split():
            expected.append((group,phase))
            if phase == 'SUPPLY_TRANSPORT' and ('SUPPLY','STAGED') in observed:
                expected.extend([('SUPPLY','STAGED'),('SUPPLY','FINAL_APPROACH')])
    if repair:
        count = observed.count(('BACK','BACK_LOADED'))
        require(count in (1,2), 'missing or duplicate repair route')
        expected.extend([('BACK','BACK_LOADED')]*count)
    require(observed == expected, f"out-of-order/incomplete route {key(rows[0][1])}")


def audit_dispatch(schedule, events, decisions, forms, stop):
    require(schedule['n']==len(forms) and schedule['begin']==START and schedule['end']==stop
            and schedule['hz']==HZ,'unmatched horizon, clock or lot')
    require(set(forms)=={f'TUBE_{i+1:02d}' for i in range(len(forms))}, 'missing order')
    require([p for p,b in sorted(forms.items(),key=lambda x:x[1][0])]==sorted(forms),
            'material feed sequence changed')
    expect={}
    for r in events:
        kind={('SUPPLY','INFEED_SETTLE'):'raw',('DELIVER','PICK_APPROACH'):'delivery',
              ('RELOAD','WRIST_RESTORE'):'repair'}.get((r['group'],r['phase']))
        if kind:
            k=(r['part_id'],2 if kind=='repair' else r['attempt'],kind)
            require(k not in expect, 'repeated carrier job')
            expect[k]=r
    trips={name:dict(raw=0,delivery=0,repair=0,total=0) for name in 'AB'}
    for d in schedule['dispatches']:
        job=expect.pop((*key(d),d['kind']),None)
        require(job is not None and type(d['tick']) is int and
                START<=d['tick']<=job['begin'] and d['carrier']==job['carrier'],'incorrect dispatch')
        if d['kind']=='repair':
            first=decisions[d['part_id'],1]
            require(first['decision']['verdict']=='REWORK' and first['tick']<=d['tick'],
                    'recovery scheduled before scan')
        trips[d['carrier']][d['kind']]+=1
        trips[d['carrier']]['total']+=1
    require(not expect and sum(v['total'] for v in trips.values())==2*len(decisions),
            'missing vehicle decision')
    return trips


def analyze(schedule):
    book, flow, decisions, forms = defaultdict(list), defaultdict(list), {}, {}
    prep = {}
    for row in schedule['orders']:
        d = row['decision']
        require(key(row) not in decisions and type(row['attempt']) is int and row['attempt'] in (1,2) and
                d.get('valid') is True and d.get('part_id') == row['part_id'] and
                d.get('attempt') == row['attempt'] and d.get('pipe_path')=='/World/'+row['part_id'] and
                type(row['tick']) is int and d.get('gap_mm') is not None and
                d['verdict'] in ('PASS','FAIL','REWORK'), 'invalid or duplicate decision')
        require(d['rack']=={'PASS':'SHIPPING','REWORK':'REWELD','FAIL':'REJECT'}[d['verdict']]
                and d['release_eligible']==(d['verdict']=='PASS'), 'unsafe material disposition')
        decisions[key(row)] = row
    for f in schedule['forming']:
        a,b = interval(f)
        require(f['part_id'] not in forms and b-a == -START, 'duplicate forming or incorrect duration')
        forms[f['part_id']] = (a,b)
        book['forming'].append((a,b,'ROLL_FORM',True))
    require(forms and min(a for a,b in forms.values()) == START, 'inconsistent first plate')
    require(set(forms)=={p for p,_ in decisions}, 'unmatched plate, missed order or duplicate terminal')
    events = sorted(split(schedule['sequence'],schedule.get('staging',[])),key=lambda s:s['begin'])
    require(events, 'empty schedule')
    cycles=[key(r) for r in events if r['phase']=='WELD']
    require(len(set(cycles))==len(cycles)==len(decisions), 'missing or duplicate weld')
    for s in events:
        require(key(s) in decisions and type(s['attempt']) is int and s['begin']>=0, 'unmatched material or invalid work clock')
        require(type(s['cycle']) is int and 1<=s['cycle']<=len(cycles) and cycles[s['cycle']-1]==key(s),
                'cycle does not match welding order')
        stage = allocate(book,s)
        if stage:
            flow[key(s)].append((stage,s))
        if s['group']=='INDEX':
            require(s['part_id'] not in prep and s['end']<=forms[s['part_id']][0] and s['attempt']==1, 'late index')
            prep[s['part_id']]=s['end']
    require(flow.keys()==decisions.keys(), 'unmatched attempts')
    for p,(f0,f1) in forms.items():
        require((p in prep)==(f0!=START and (schedule['policy']!='batch' or (int(p[-2:])-1)%3!=0)),
                'unexpected or missing fork index')
    stop=max(s['end'] for s in events)
    trips=audit_dispatch(schedule,events,decisions,forms,stop)
    waits = {k:[] for k in STAGE}
    gaps, passes, parts, signatures = [],[],[],[]
    repair_rack=[]
    for p in sorted(forms):
        count=sum(k[0]==p for k in flow)
        require((p,1) in flow, 'first attempt missing')
        cursor=START
        carrier=None
        for n in range(1,count+1):
            rows=flow[p,n]
            order=decisions[p,n]
            verdict=order['decision']['verdict']
            repair=verdict=='REWORK'
            require(repair==(n<count), 'missing or excess repair')
            check_phases(rows,n,repair)
            q={k:0 for k in STAGE if (n==1 or k not in ('raw','infeed')) and (repair or k!='rework')}
            enter=cursor
            def hold(stage,end,reason):
                require(end>=cursor, f'{p} attempt {n} overlaps at {end}')
                if end>cursor:
                    q[stage]+=end-cursor
                    gaps.append(dict(part_id=p,attempt=n,stage=stage,begin=cursor,end=end,reason=reason))
            if n==1:
                f0,f1=forms[p]
                hold('raw',f0,'FORMING')
                cursor=f1
                require(cursor<=rows[0][1]['begin'], 'supply before forming complete')
                if cursor<rows[0][1]['begin']:
                    book['feeder'].append((cursor,rows[0][1]['begin'],'ON_FORK',False))
            service=(-START if n==1 else 0)
            previous=''
            current_carrier=None
            for stage,r in rows:
                a,b=interval(r)
                g,ph,v=r['group'],r['phase'],r.get('carrier')
                hold(stage,a,ph)
                if a>cursor and previous in ('AMR_CLEAR','BACK_LOADED','SUPPLY_DOCK','TRANSPORT'):
                    require(v==current_carrier, 'loaded carrier changed while waiting')
                    book[v].append((cursor,a,'HELD_LOAD',False))
                if ph=='STAGED':
                    q[stage]+=b-a
                    gaps.append(dict(part_id=p,attempt=n,stage=stage,begin=a,end=b,reason=ph))
                else:
                    service+=b-a
                if g=='SUPPLY' and ph=='INFEED_SETTLE':
                    carrier=v
                if g in ('SUPPLY','LOAD'):
                    require(carrier==v, 'carrier changed between supply and release')
                if g=='DELIVER':
                    if ph=='PICK_APPROACH':
                        carrier=v
                    require(carrier==v, 'outbound carrier changed')
                if g=='VISION':
                    require(order['tick']==b, 'decision outside scan completion')
                if g=='SORT' and ph=='RETRACT_OPEN':
                    sorted_at=b
                if g=='RELOAD' and ph=='PICK_LIFT':
                    repair_rack.append((sorted_at,b,'REWORK',True))
                if g=='RELOAD' and ph=='WRIST_RESTORE':
                    carrier=v
                if g in ('RELOAD','BACK'):
                    require(carrier==v, 'carrier changed during rework')
                if g not in ('SUPPLY','RESET','BACK'):
                    signatures.append((p,n,g,ph,b-a))
                if g=='SUPPLY' and ph not in ('SUPPLY_TRANSPORT','STAGED','FINAL_APPROACH'):
                    signatures.append((p,n,g,ph,b-a))
                previous,current_carrier=ph,v
                cursor=b
            require(enter+service+sum(q.values())==cursor, 'unaccounted time')
            for k,value in q.items():
                waits[k].append(value)
            passes.append(dict(part_id=p,attempt=n,verdict=verdict,sort_end_s=(sorted_at-START)/HZ,
                               completed_s=(cursor-START)/HZ,service_s=service/HZ,
                               wait_s={k:v/HZ for k,v in q.items()}))
        parts.append(dict(part_id=p,attempts=count,verdict=verdict,lead_s=(cursor-START)/HZ,
                          after_start_s=(cursor-forms[p][0])/HZ))
    usage(repair_rack,stop,'rework rack')
    resources={k:usage(book[k],stop,k) for k in RESOURCE}
    summary={k:dict(count=len(q),mean_s=sum(q)/len(q)/HZ if q else 0.,
                    total_s=sum(q)/HZ,max_s=max(q,default=0)/HZ) for k,q in waits.items()}
    duration=(stop-START)/HZ
    total=len(parts)
    passed=sum(p['verdict']=='PASS' for p in parts)
    require(max(p['lead_s'] for p in parts)==duration,'session extends beyond last disposition')
    return dict(duration_s=duration, completed=total, passed=passed, failed=total-passed,
                trips=trips, mean_in_process_queue_s=sum(v['total_s'] for k,v in summary.items() if k!='raw')/total,
                reworks=len(passes)-total, inspections=len(passes),
                finished_per_h=total*3600/duration, accepted_per_h=passed*3600/duration,
                mean_lead_s=sum(p['lead_s'] for p in parts)/total,
                mean_after_start_s=sum(p['after_start_s'] for p in parts)/total,
                resources=resources, waits=summary, parts=parts, passes=passes, queue_intervals=gaps,
                process_times_sha256=hashlib.sha256(json.dumps(sorted(signatures)).encode()).hexdigest())


def compare(batch,dynamic):
    x,y=analyze(batch),analyze(dynamic)
    require([(p['part_id'],p['attempt'],p['verdict']) for p in x['passes']]==
            [(p['part_id'],p['attempt'],p['verdict']) for p in y['passes']], 'different jobs or outcomes')
    require(x['process_times_sha256']==y['process_times_sha256'], 'unmatched processing times')
    profiles=[{key(o):o['decision'].get('gap_mm') for o in s['orders']} for s in (batch,dynamic)]
    require(profiles[0]==profiles[1], 'unmatched input defect profiles')
    diff={k:y[k]-v for k,v in x.items() if isinstance(v,(float,int))}
    for k in ('resources','waits'):
        diff[k]={name:{item:y[k][name][item]-v for item,v in obj.items() if isinstance(v,(float,int))}
                 for name,obj in x[k].items()}
    diff.update(duration_reduction_pct=-100*diff['duration_s']/x['duration_s'],
                throughput_gain_pct=100*diff['finished_per_h']/x['finished_per_h'],
                good_gain_pct=100*diff['accepted_per_h']/x['accepted_per_h'] if x['accepted_per_h'] else None)
    return dict(batch=x,dynamic=y,delta=diff)

KPI = {'duration_s':'소요 시간 (초)', 'completed':'최종 분류 (개)', 'passed':'출하 (개)', 'failed':'격리 (개)',
       'inspections':'검사 (회)', 'reworks':'재용접 (회)', 'finished_per_h':'최종 분류량 (개/시간)',
       'accepted_per_h':'양품 생산량 (개/시간)', 'mean_lead_s':'주문부터 최종 분류까지 (초/장)',
       'mean_after_start_s':'성형 시작부터 최종 분류까지 (초/장)',
       'mean_in_process_queue_s':'성형 시작 이후 누적 대기 (초/장)'}


def _report(result):
    x,y,d=result['batch'],result['dynamic'],result['delta']
    n=x['completed']
    rows=[
        f"# 판재 {n}장 생산 일정 비교",
        "",
        f"기존 3장 병렬 배치를 반복했을 때보다 연속 운전에서 총 소요 시간이 "
        f"{-d['duration_s']:,.1f}초 줄었다. 주문 {n}장 중 두 방식 모두 {y['passed']}개를 출하하고 "
        f"{y['failed']}개를 격리했다. 시간당 최종 분류량의 변화율은 {d['throughput_gain_pct']:+.2f}%다.",
        "",
        "기존 Isaac Sim의 3장 공정 기록에 기반한 **이산사건 모의 결과**다. 각 시편과 시도에 같은 검사 결과를 적용했다. "
        "같은 시편을 재용접할 때는 별도 시도로 기록하고 최종 분류량에는 한 번만 포함했다.",
        "",
        "## 생산량과 시간",
        "",
        "|항목|기존 병렬|동적 연속|연속 − 병렬|",
        "|---|---:|---:|---:|",
    ]
    for k,label in KPI.items():
        digits=0 if k in ('completed','passed','failed','inspections','reworks') else 3 if k.endswith('per_h') else 2
        rows.append(f"|{label}|{x[k]:,.{digits}f}|{y[k]:,.{digits}f}|{d[k]:+,.{digits}f}|")
    rows.extend([
        "",
        "모든 주문을 첫 판재 성형 시작에 동시에 접수했다. 기록의 −3,312틱을 경과 시간 0초로 두고 "
        "마지막 분류 작업이 끝날 때까지 120 Hz 기준으로 계산했다. 시간당 분류량과 양품 생산량은 분류 수와 "
        "출하 수를 각각 총 소요 시간으로 나누고 3,600을 곱했다. 해당 물량에 대한 시간당 환산값이다.",
        "",
        "## 설비별 가동률",
        "",
        "|설비|병렬 가동 초|연속 가동 초|병렬 %|연속 %|차이 %p|",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for k,label in RESOURCE.items():
        a,b,c=[o['resources'][k] for o in (x,y,d)]
        rows.append(f"|{label}|{a['busy_s']:,.1f}|{b['busy_s']:,.1f}|{a['utilization_pct']:.2f}|"
                    f"{b['utilization_pct']:.2f}|{c['utilization_pct']:+.2f}|")
    rows.extend([
        "",
        "가동률은 각 설비가 작업 명령을 수행한 시간을 해당 방식의 총 소요 시간으로 나눈 값이다. "
        "성형 셀은 판재 투입에서 하중 제거와 포크 인계까지, 검사 카메라는 검사 창 전체, 아크는 아크가 켜진 구간만 집계한다. "
        "빈차 운행과 로봇 복귀도 가동에 포함한다. 점유 시간은 가동과 정지 예약을 합한다. "
        "인계 중 정지, 도크 대기, 적재 상태로 출발 대기, 촬영 중 로봇 정지, 성형품의 포크 대기는 해당 설비의 정지 예약에 넣었다. "
        "자동 공구 교환 동작은 용접 로봇 가동에 포함한다. 가동률은 설비별로 시간이 겹쳐 합계가 100%를 넘을 수 있다.",
        "",
        "### AMR별 적재 이송 배정",
        "",
        "|방식|차량|성형품 공급|검사대 이송|재용접 회송|합계|",
        "|---|---|---:|---:|---:|---:|",
    ])
    for label,o in [('기존 병렬',x),('동적 연속',y)]:
        for k,t in o['trips'].items():
            rows.append(f"|{label}|{k}|{t['raw']}|{t['delivery']}|{t['repair']}|{t['total']}|")
    rows.extend([
        "",
        "배차 건수는 적재 이송을 기준으로 센다. 경유지에서 나눈 회송은 1건이며 빈차 복귀는 제외한다. "
        "연속 운전에서는 예상 적재 시각과 차량 간 업무량 격차에 대한 비용을 함께 비교한다. "
        "검사대 이송 배정 건수 격차 1건당 15초를 더해 차량 선택에 반영한다.",
        "",
        "## 공정별 대기",
        "",
        "|공정|방식별 건수|병렬 평균 초|연속 평균 초|차이 초|병렬 최대 초|연속 최대 초|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for k,label in STAGE.items():
        a,b,c=[o['waits'][k] for o in (x,y,d)]
        rows.append(f"|{label}|{a['count']}|{a['mean_s']:,.2f}|{b['mean_s']:,.2f}|{c['mean_s']:+,.2f}|"
                    f"{a['max_s']:,.1f}|{b['max_s']:,.1f}|")
    rows.extend([
        "",
        "대기 시간은 선행 작업 완료 후 다음 작업을 시작하기까지의 공백을 다음 공정에 배정한다. "
        "공정 내부의 공백도 포함한다. 필수 이동, 공구 교환, 자리 잡기, 촬영 창 등은 작업 시간으로 처리한다. "
        "공급·도킹은 성형 뒤 포크 대기와 도크 진입 전 경유지 정차를 합산한다. "
        "재용접 회송은 대기 랙 분류 종료 후 회수 작업까지의 공백과 회송 중 추가 대기를 합산한다. "
        "대기 0초여도 회수·회송·재용접 작업은 진행된다. 공정별 평균에는 0초인 건도 포함한다.",
        "",
        f"두 방식 모두 {n}장이 성형과 공급을 거치며, 용접부터 분류까지는 재검사 포함 {x['inspections']}회, "
        f"재용접 회송은 {x['reworks']}회다. ‘성형 시작 이후 누적 대기’는 투입 전 대기를 제외한 모든 공정 대기 합계를 "
        f"최초 판재 {n}장으로 나눈 값이다. 공정별 평균을 더한 값과 다르다.",
        "",
        "연속 운전에서 다음 판재를 미리 성형한 뒤 재용접품을 먼저 처리하면 포크에 놓인 원통이 더 오래 기다릴 수 있다. "
        "검사 이송에서는 재용접 회송 차량이 교차로를 통과할 때까지의 출발 대기가 발생할 수 있다. "
        "두 정책 간 차이는 배치 전환, 빈차 경로, 배차와 재용접 순서를 함께 바꾼 결과다.",
    ])
    if 'no_credit' in result:
        alt=result['no_credit']
        rows.extend([
            "",
            "## 재용접 우선순위만 바꾼 비교",
            "",
            "재용접을 먼저 처리했을 때 다음 용접 시작이 지연되는 시간이 랙 대기 시간과 기본 가산 시간의 합 이하면 "
            "재용접을 우선한다. 동적 배차와 랙 대기 반영 규칙을 유지하고 가산 시간만 0초와 60초로 달리했다.",
            "",
            "|항목|가산 0초|가산 60초|60초 − 0초|",
            "|---|---:|---:|---:|",
        ])
        for k,label in [('duration_s','총 소요 시간 (초)'),('finished_per_h','최종 분류량 (개/시간)'),
                        ('raw','성형 투입 전 (초/장)'),('infeed','공급·도킹 (초/장)'),
                        ('outbound','검사 이송 (초/회)'),('rework','재용접 회송 (초/회)')]:
            a,b=[s[k] if k in KPI else s['waits'][k]['mean_s'] for s in (alt,y)]
            rows.append(f"|{label}|{a:,.3f}|{b:,.3f}|{b-a:+,.3f}|")
        rows.extend([
            "",
            f"가산만 변경했을 때 처리량 변화는 {100*(y['finished_per_h']/alt['finished_per_h']-1):+.2f}%다. "
            "이는 이 주문 순서와 서비스 시간에서 관찰한 값이다. 다른 주문 조합에서 60초가 가장 적절한지는 추가 검증이 필요하다.",
        ])
    rows.extend([
        "",
        "## 비교 조건과 한계",
        "",
        "- 기존 병렬은 3장 단위로 로봇과 AMR의 초기 상태 복원을 0초로 가정한다. 마지막 묶음이 3장 미만이면 남는 작업은 생략한다. "
        "연속 운전은 매번 배치를 초기화하지 않으며 AMR 두 대를 재배정한다. 두 방식에서 랙의 완제품 반출과 자재 보충 지연은 제외했다.",
        "- 시편별 시도, 비드 결손 길이, 분류 결과와 용접·검사·분류 등 공통 작업시간의 일치를 확인했다. 빈차 경로·손목 복귀·경유지 정차·회송 경로는 정책이 결정한다. "
        "가동과 정지 예약 시간의 중복, 동시 이중 배정, 검사 전 분류, 누락된 회송 또는 중복 완료는 검증 오류로 처리한다.",
        "- 같은 공정 시간과 결함 패턴을 반복한 단일 대응 시나리오다. 모의 실행의 개별 시편을 독립 표본으로 간주하거나 "
        "생산 현장의 성능과 실제 용접품의 품질을 추정하지 않았다.",
        "",
        "[비교 그래프](comparison.svg) · [설비별 시간](resources.csv) · [공정별 대기](waits.csv) · "
        "[시도별 내역](attempts.csv) · [전체 집계](metrics.json)",
    ])
    return '\n'.join(rows)+'\n'


def export(result, output):
    if __package__:
        from .render_metrics import chart
    else:
        from render_metrics import chart
    root=Path(output)
    root.mkdir(parents=True,exist_ok=True)
    (root/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (root/'comparison.md').write_text(_report(result),encoding='utf-8')
    (root/'comparison.svg').write_text(chart(result,RESOURCE,STAGE),encoding='utf-8')
    keys=[k for k in ('batch','dynamic','no_credit') if k in result]
    for name,labels,fields in [
        ('resources',RESOURCE,['busy_s','blocked_s','idle_s','occupied_s','utilization_pct','occupancy_pct']),
        ('waits',STAGE,['count','mean_s','max_s','total_s']),
    ]:
        with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['policy','name','label',*fields])
            for policy in keys:
                for item,label in labels.items():
                    rec=result[policy][name][item]
                    writer.writerow([policy,item,label,*[round(rec[k],6) for k in fields]])
    with (root/'attempts.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['policy','part_id','attempt','verdict','sort_end_s','completed_s','service_s',
                         *['wait_'+k+'_s' for k in STAGE]])
        for policy in keys:
            for r in result[policy]['passes']:
                writer.writerow([policy,r['part_id'],r['attempt'],r['verdict'],r['sort_end_s'],
                                 r['completed_s'],r['service_s'],*[r['wait_s'].get(k,'') for k in STAGE]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('batch','dynamic','output'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--no-credit',type=Path)
    args=parser.parse_args()
    def load(p):
        return json.loads(p.read_bytes())
    batch,dynamic=load(args.batch),load(args.dynamic)
    result=compare(batch,dynamic)
    if args.no_credit:
        result['no_credit']=compare(batch,load(args.no_credit))['dynamic']
    result['inputs_sha256']={k:hashlib.sha256(getattr(args,k).read_bytes()).hexdigest()
                             for k in ('batch','dynamic','no_credit') if getattr(args,k)}
    export(result,args.output)
    print('Validated',result['dynamic']['completed'],'plates and',result['dynamic']['inspections'],'inspections per policy')
    print('Duration (s)',result['batch']['duration_s'],result['dynamic']['duration_s'])


if __name__ == '__main__':
    main()
