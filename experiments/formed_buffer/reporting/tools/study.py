"""Paired CPU replay for the FDW-Buffer workshop.

Run from FDW-Buffer with fdw-ops-edit on PYTHONPATH:
    python -B tools/study.py analysis

The previous adaptive controller is run unmodified. Only comparison outputs
use the viewer's baseline/adaptive labels. Inputs and earlier runs are read-only.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import itertools
import json
import math
import platform
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
I = ROOT / 'input'
sys.path[:0] = [str(ROOT/'experiments'/k) for k in
                ('formed_buffer', 'formed_adaptive', 'formed_recovery', 'formed_auto')]
import adaptive as prior
import buffered as new
import audit_adaptive as audit
import kpi
from kpi import require, prev


def read(p):
    return json.loads(p.read_bytes())


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def save(p, x):
    p.write_bytes(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=1).encode())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


PINNED = {
    'adaptive.json': '9a0b05479af8662d3087efa66982c6f626f6205df3a48714b3937090dd17eee2',
    'design.json': 'c2a89e2606a56a81d420a64c6c2bfbcaf4726a78a4115479878815d926100dd6',
    'formed_line_20261230_233251_138443ae.json':
        'a25bdde0516b99f89730b4c93c077df3da8c1b2169e904144d238b202c068dbc',
}
for filename, expected in PINNED.items():
    require(sha(I/filename) == expected, 'changed input ' + filename)
design = read(I / 'design.json')
reference = read(next(I.glob('formed_line_*.json')))
fixed = read(I / 'adaptive.json')
profiles = {kpi.key(o): o['decision'] for o in fixed['orders']}
names = design['triggers']
HZ = design['hz']
require(HZ == kpi.HZ == 120 and len(profiles) == 16 and len(set(design['seeds'])) == 30,
        'unexpected clock or design')
for algo in (prior, new):
    require(algo.OUTAGES == dict(zip(names, (n*HZ for n in design['seconds'])))
            and algo.UPDATE == design['update_s']*HZ and
            [algo.initial(k, 0)/HZ for k in names] == design['eta_offset_s'],
            'inconsistent outage inputs')


def exposure(log):
    seq=log['sequence']
    F=log['forming']
    W=[r for r in seq if r['phase']=='WELD']
    S=[r for r in seq if r['phase']=='RGB_SCAN']
    def time(*src):
        return sum(max(0,min(x['end'] for x in rows)-max(x['begin'] for x in rows))
                   for rows in itertools.product(*src))/HZ
    return dict(form_arc=time(F,W),form_scan=time(F,S),arc_scan=time(W,S),form_arc_scan=time(F,W,S))

def check_updates(algo,d,fs,obs):
    # Replan on the first estimate, then change only the unexecuted suffix
    # on the maintenance update. Confirm exact equality to the compact trace.
    seen,quotes={},{}
    plan=algo.plan(reference,True,seen,obs)
    trace=[]
    for f in d['faults']:
        kind=f['kind']
        t=algo.trigger(plan,kind)
        seen[kind]=quotes[kind]=algo.initial(kind,fs[kind])
        proposal=algo.plan(reference,True,seen,obs,promises=quotes)
        require(algo.prefix(plan,t)==algo.prefix(proposal,t),'early ETA changed history')
        update=t+algo.UPDATE
        seen[kind]=fs[kind]
        revised=algo.plan(reference,True,seen,obs,promises=quotes)
        require(algo.prefix(proposal,update)==algo.prefix(revised,update),'committed history changed')
        require(algo.incident(plan,revised,kind,t,seen[kind])==f,'wrong incident')
        trace.append(dict(kind=kind,tick=update,first=t+quotes[kind],actual=t+seen[kind],
                     old_after=algo.incident(plan,proposal,kind,t,quotes[kind])['after'],new_after=f['after']))
        plan=revised
    require(d['sequence']==plan.seq and d['dispatches']==plan.dispatches and
            d['forming']==list(plan.due.values()),'updated policy != executed suffix')
    return trace

def result(d,fs):
    x=prev.analyze(d)
    check_carriers(d)
    kpi.inventory(d,x)
    require((x['completed'],x['passed'],x['failed'],x['inspections'],x['reworks'])==(12,8,4,16,4),'wrong outcome')
    require(d['fleet']['static_route_verified'] and d['fleet']['min_center_distance_m']>=d['fleet']['min_center_distance_required_m'],'fleet')
    book=defaultdict(list)
    for s in prev.split(d['sequence'],[]):prev.allocate(book,s)
    for f in d['forming']:book['forming'].append((f['begin'],f['end'],'ROLL_FORM',True))
    require([r['kind'] for r in d['faults']]==list(fs),'fault vector')
    off=Counter()
    x['faults']=[]
    for f in d['faults']:
        a,b=f['begin'],f['end']
        kind=f['kind']
        who,part,_=kpi.CASES[kind]
        require((f['part_id'],f['resource'])==(part,who) and kpi.trigger(kind,d['sequence'])==a and b-a==fs[kind],'fault input')
        require(not any(kpi.overlap(a,b,u,v) for u,v,_,_ in book[who]),'work during outage')
        resume=min(u for u,v,p,m in book[who] if u>=b)
        move=min(u for u,v,p,m in book[who] if u>=b and m)
        require(resume==f['resume'],'first use')
        if kind=='machine':target,=[s for s in d['forming'] if s['part_id']==part]
        else:target=prior.phase(d['sequence'],part,'INFEED_SETTLE' if kind=='battery' else 'PICK_APPROACH')
        require(target['begin']==f['after'] and target.get('carrier')==f['to_carrier'],'wrong allocation')
        x['faults'].append(dict(f,duration_s=(b-a)/HZ,elapsed_onset_s=(a+3312)/HZ,elapsed_clear_s=(b+3312)/HZ,
                        resource_reused_s=(resume+3312)/HZ,resource_motion_s=(move+3312)/HZ,
                        after_clear_until_active_s=(move-b)/HZ,rescheduled_by_s=(f['after']-f['before'])/HZ,action_s=(f['after']+3312)/HZ))
        off[who]+=b-a
    for k,r in x['resources'].items():
        available=x['duration_s']-off[k]/HZ
        require(r['busy_s']<=available+1.e-7,'busy exceeds available')
        r.update(available_s=available,downtime_s=off[k]/HZ,availability_pct=100*available/x['duration_s'],
                 utilization_available_pct=100*r['busy_s']/available)
    ledger=audit.weld_occupancy(d['sequence'])
    require(abs(ledger['busy_s']-x['resources']['weld_robot']['busy_s'])<1.e-6,'weld time')
    x.update(overlap_seconds=exposure(d),weld_idle_s=ledger['between_jobs_and_on_jig_s'],weld_ledger=ledger)
    repair_metrics(d,x)
    return x

def check_carriers(log):
    """Check dock continuity independently from the planner's bid and route costs."""
    require(log['scenario'] in ('adaptive', 'buffer'), 'unexpected policy')
    bay = 4272 if log['scenario'] == 'buffer' else 4920
    at = dict(A='stock', B='berth')
    moves = dict(ENTER_STOCK=('berth','stock',2268), SUPPLY_TRANSPORT=('stock','weld',3396),
                 TRANSPORT=('weld','inspect',3984), BACK_EMPTY=('inspect','weld',3984),
                 BYPASS_STOCK=('inspect','stock',8016), BACK_STOCK=('weld','stock',3396))
    rows = sorted((s for s in log['sequence'] if s.get('carrier')), key=lambda s:s['begin'])
    for r in rows:
        p,g,v = r['phase'],r['group'],r['carrier']
        motion = moves.get(p)
        if p=='BACK_LOADED':
            motion = ('inspect','bay',bay) if at[v]=='inspect' else ('bay','weld',588)
        if motion:
            origin,destination,span = motion
            require(at[v]==origin and r['end']-r['begin']==span,
                    f'carrier {v} discontinuity or incorrect travel duration at {p}')
            at[v]=destination
        else:
            spot = 'weld'
            if g=='SUPPLY' and p.startswith('INFEED_'):
                spot = 'stock'
            elif g=='RELOAD' or g=='DELIVER' and p.startswith(('UNLOAD_', 'TO_INSPECTION', 'INSPECT_')):
                spot = 'inspect'
            require(at[v]==spot, f'carrier {v} missing at {p}')
    return at


def repair_metrics(d, x):
    # Separate a tube queued at the rack from a weld robot idling while it
    # is reloaded and carried back. These intervals are not additive.
    seq = d['sequence']
    bay, crossing = (4272, 2676) if d['scenario'] == 'buffer' else (4920, 3108)
    expected = [bay/HZ, 588/HZ]
    require(d['fleet']['repair_durations_s'] == expected and
            d['fleet']['bypass_stock_duration_s'] == 66.8, 'incorrect travel data')
    repairs = []
    for job in (j for j in d['dispatches'] if j['kind'] == 'repair'):
        p = job['part_id']
        rows = [s for s in seq if s['part_id'] == p]
        def get(group, phase, attempt=1):
            event, = [s for s in rows if (s['group'],s['phase'],s['attempt']) ==
                      (group,phase,attempt)]
            return event
        scan = get('VISION','RGB_SCAN')
        rack = get('SORT','RETRACT_OPEN')
        reload = get('RELOAD','WRIST_RESTORE')
        ready = get('RELOAD','AMR_CLEAR')
        first, second = [s for s in rows if s['phase'] == 'BACK_LOADED']
        load = get('LOAD','APPROACH_OPEN',2)
        prev_cycle = [s for s in seq if s['cycle'] == load['cycle']-1 and s['group'] == 'DELIVER']
        clear, = [s for s in prev_cycle if s['phase'] == 'AMR_CLEAR']
        depart, = [s for s in prev_cycle if s['phase'] == 'TRANSPORT']
        require(job['tick'] == scan['end'] and load['cycle'] == scan['cycle']+2 and
                rack['end'] == reload['begin'] and ready['end'] == first['begin'] and
                first['end'] == second['begin'] and second['end'] == load['begin'] and
                first['end']-first['begin'] == bay and second['end']-second['begin'] == 588 and
                depart['begin'] == max(clear['end'], first['begin'] + crossing),
                'repair clock or intersection reservation ' + p)
        repairs.append(dict(part_id=p, carrier=job['carrier'],
                    rack_queue_s=(reload['begin']-rack['end'])/HZ,
                    rack_to_load_s=(load['begin']-rack['end'])/HZ,
                    scan_to_load_s=(load['begin']-scan['end'])/HZ,
                    loaded_drive_s=(load['begin']-first['begin'])/HZ,
                    arrival_wait_s=(load['begin']-clear['end'])/HZ,
                    crossing_release_s=(depart['begin']-first['begin'])/HZ,
                    outbound_hold_s=(depart['begin']-clear['end'])/HZ))
    ledger = x['weld_ledger']
    repair = ledger['arrival_wait_s']['repair']
    require(len(repairs)==4 and math.isclose(sum(r['arrival_wait_s'] for r in repairs), repair),
            'inconsistent repair arrival wait')
    x.update(returns=repairs, repair_arrival_s=repair, fresh_arrival_s=ledger['arrival_wait_s']['fresh'],
             jig_wait_s=ledger['on_jig_wait_s'], repair_mean_s=repair/len(repairs),
             drive_total_s=sum(r['loaded_drive_s'] for r in repairs),
             fork_mean_s=x['fork_wait_s']/x['completed'])


def pair_service(a,b,obs=profiles):
    require(a['scenario']=='adaptive' and b['scenario']=='buffer' and
            kpi.paired_identity(a)==kpi.paired_identity(b) and
            (obs is not profiles or kpi.paired_identity(a)==kpi.paired_identity(fixed)),
            'unmatched order, inspection or scenario')
    # Include empty drives, every robot operation and index moves. Every
    # duration must agree except the first segment of the four loaded returns.
    def signature(d):
        return Counter((*kpi.key(r),r['group'],r['phase'],r['end']-r['begin'])
                       for r in prev.split(d['sequence'],d['staging']))
    x,y = signature(a),signature(b)
    repaired = [o['part_id'] for o in fixed['orders'] if o['decision']['verdict']=='REWORK']
    def allowed(span):
        return Counter((p,1,'BACK','BACK_LOADED',span) for p in repaired)
    require(x-y==allowed(4920) and y-x==allowed(4272), 'unpaired travel or service duration')
    require(a['buffer_ticks']==b['buffer_ticks']==240 and
            a['fleet']['obstacle_count']==b['fleet']['obstacle_count'], 'different equipment')


def run_pair(fs,obs=profiles):
    d0 = prior.build(reference,fs,obs)
    d1 = new.build(reference,fs,obs)
    pair_service(d0,d1,obs)
    a,b = result(d0,fs),result(d1,fs)
    for algo,x,d in ((prior,a,d0),(new,b,d1)):
        x['updates'] = check_updates(algo,d,fs,obs)
    return (a,b),(d0,d1)


def stimulus(seed,p,scale):
    rng=random.Random(seed)
    u=[rng.random() for _ in names]
    fs={}
    for k,prob,base in zip(names,u,design['seconds']):
        j=design['relative_jitter']
        duration=round(HZ*base*scale*(1+rng.uniform(-j,j)))
        if prob<p:fs[k]=duration
    return fs

def score(metrics):
    a,b=metrics
    out=dict(baseline_s=a['duration_s'],adaptive_s=b['duration_s'],delta_s=b['duration_s']-a['duration_s'],
             gain_pct=100*(a['duration_s']/b['duration_s']-1),base_overlap_s=a['overlap_seconds']['form_arc_scan'],overlap_s=b['overlap_seconds']['form_arc_scan'])
    for key,x in zip(['base','new'],[a,b]):
        out.update({key+'_'+k:x[k] for k in ('weld_idle_s','mean_wip','peak_wip','repair_arrival_s','fresh_arrival_s','jig_wait_s',
                        'drive_total_s','fork_mean_s','mean_in_process_queue_s','mean_total_queue_s','finished_per_h','accepted_per_h')})
        out.update({key+'_'+k+'_pct':r['utilization_pct'] for k,r in x['resources'].items()})
        out.update({key+'_'+k+'_s':r['mean_s'] for k,r in x['waits'].items()})
    return out

def ci(values):
    x=np.array(values)
    rng=np.random.default_rng(design['bootstrap_seed'])
    means=x[rng.integers(len(x),size=(design['bootstrap_n'],len(x)))].mean(axis=1)
    return np.quantile(means,[.025,.975]).tolist()

def ablation():
    """Isolate the supply-timing effect on the combined nominal trace only.

    The buffer module is private to this CPU process. Rebuild its entire plan,
    audits and ETA updates with the predecessor's roll rule, then restore it.
    """
    from unittest.mock import patch
    def baseline_roll(seq,idx,seen,orders):
        return prior.roll_window(seq,idx,seen)
    with patch.object(new,'roll_window',baseline_roll):
        d=new.build(reference,new.OUTAGES,profiles)
        x=result(d,new.OUTAGES)
        x['updates']=check_updates(new,d,new.OUTAGES,profiles)
    pair_service(fixed,d)
    return x,d


def report(r):
    a,b,m = r['baseline'],r['adaptive'],r['route_only']
    c,delta = r['checks'],r['case_deltas']['combined']
    lines = ['# 재용접 회송 경로와 공급 버퍼를 바꾼 12장 생산 비교','',
        f"복합 장애 조건에서 12장 처리가 **{a['duration_s']:,.1f}초에서 {b['duration_s']:,.1f}초**로 단축됐다. "
        f"시간당 최종 분류량은 {delta['throughput_gain_pct']:.3f}% 증가했다. "
        f"용접 로봇의 공정 중 대기는 {-delta['weld_idle_s']:.1f}초, 평균 재공품은 {-delta['mean_wip']:.3f}개 줄었다. "
        f"최대 재공품은 두 정책 모두 {b['peak_wip']}개였다.",'',
        "비교 대상은 **기존 적응형**과 **회송·공급 개선형**이다. "
        "동일한 판재 12장과 검사 결과 16건을 두 정책에서 이산사건 방식으로 재생했다. "
        "최종 출하 8개와 격리 4개를 집계했다. 01·04·07·10번의 재용접 4회는 추가 생산량에서 제외했다.",'',
        '![복합 장애에서 용접 대기시간과 판재별 포크 대기](comparison.svg)','',
        '## 회송과 공급의 효과 분리','',
        '- 회송차는 검사대에서 서쪽 대기 차로까지 한 번에 후진한다. 기존과 같은 가감속·회전 조건을 적용했다. '
        '빈차 우회 경로와 최종 4.9초 도크 진입은 유지했다. 적재 회송차의 출발부터 다른 차량의 교차로 진입 허용까지는 25.9초에서 22.3초로 바뀌었다. '
        '개선 경로에서 첫 회전과 후진을 마친 뒤 1.7초의 여유를 포함한다.',
        '- 02번은 공급을 시작하기 29.6초 전에 성형을 시작한다. 성형에 27.6초, 안착에 2초를 배정했다. '
        '그 뒤에는 첫 검사에서 재용접 판정을 받은 판재가 두 장 이상이면 판재 번호의 평균 간격을 추정한다. '
        '재용접이 예상되면 포크에 올릴 다음 판재를 보류한다. 실제 재용접 판정 뒤 해당 아크가 켜질 때 투입한다. '
        '예상이 틀리면 검사 완료 다음 틱에 투입한다. 이 기록에서 09·12번이 지연 투입됐다.',
        '- 같은 장애를 넣고 회송 경로만 바꾼 추가 계산을 수행했다. 회송만 바꾼 일정과 전체 개선 일정에서 성형 시각 외 모든 기록이 일치했다.','',
        '| 복합 장애 | 총 시간 (초) | 용접 대기 (초) | 포크 대기 (초/장) | 평균 재공품 (개) | 세 공정 동시 가동 (초) |',
        '|---|---:|---:|---:|---:|---:|']
    for title,x in (('기존 적응형',a),('회송만 변경',m),('회송과 공급 변경',b)):
        lines.append(f"| {title} | {x['duration_s']:,.1f} | {x['weld_idle_s']:.1f} | {x['fork_mean_s']:.2f} | "
                     f"{x['mean_wip']:.3f} | {x['overlap_seconds']['form_arc_scan']:.1f} |")
    lines+=['',f"공급 조정만으로 포크 대기가 장당 {m['fork_mean_s']-b['fork_mean_s']:.2f}초 줄었다. "
        f"회송과 공급 변경을 합치면 투입 전 대기는 {delta['waits']['raw']['mean_s']:.3f}초 늘고, "
        f"투입 뒤 대기는 {-delta['mean_in_process_queue_s']:.3f}초 줄어 장당 누적 대기는 {-delta['mean_total_queue_s']:.2f}초 줄었다. "
        "처음 두 재용접을 관측하기 전인 03·06번은 여전히 포크에서 오래 대기한다.",'',
        '## 용접 로봇이 기다린 이유','',
        '용접 로봇의 공정 중 대기는 직전 소재를 이송차에 내려놓고 다음 소재가 도착하기까지의 간격과 클램프 해제 후 픽업 대기를 합산했다. '
        '첫 소재 도착 전, 마지막 이송 후, 지그 가동·안착 구간은 이 지표에서 제외했다. 지그 위 파지 대기는 로봇 정지 시간을 포함한다.','',
        '| 대기 또는 주행 | 기존 (초) | 개선 (초) | 차이 (초) |',
        '|---|---:|---:|---:|']
    for key,label in [('fresh_arrival_s','신규 소재 도착 11회'),('repair_arrival_s','재용접품 도착 4회'),
                      ('jig_wait_s','지그 위 파지 16회'),('weld_idle_s','용접 로봇 대기 합계'),
                      ('drive_total_s','별도 집계한 회송차 적재 주행 4회')]:
        lines.append(f"| {label} | {a[key]:.1f} | {b[key]:.1f} | {delta[key]:+.1f} |")
    lines+=['',f"용접 로봇의 재용접품 도착 대기는 회당 {a['repair_mean_s']:.1f}초에서 {b['repair_mean_s']:.1f}초로 줄었다. "
        f"지그 위 파지 대기는 총 {delta['jig_wait_s']:.1f}초 늘었다. "
        "재용접 랙에서 인출을 시작하기까지의 대기는 두 정책에서 모두 0초다. 인출·이동 중의 로봇 대기와 소재의 작업 대기를 구분했다. "
        "회송차 주행 시간은 로봇 대기와 겹쳐 합산할 수 없다.",'',
        '## 생산성과 병렬 가동','',
        '| 조건 | 시간 (초) | 최종 분류 (개/시간) | 양품 (개/시간) | 용접 대기 (초) | 세 공정 동시 (초) |',
        '|---|---:|---:|---:|---:|']
    for case,(u,v) in r['policy_pairs'].items():
        x,y = r[u],r[v]
        values=[f"{x[k]:,.{n}f} → {y[k]:,.{n}f}" for k,n in
                [('duration_s',1),('finished_per_h',3),('accepted_per_h',3),('weld_idle_s',1)]]
        values.append(f"{x['overlap_seconds']['form_arc_scan']:.1f} → {y['overlap_seconds']['form_arc_scan']:.1f}")
        lines.append('| '+' | '.join([kpi.CASE_NAMES[case],*values])+' |')
    lines+=['','왼쪽 값은 기존, 오른쪽은 개선이다. 생산량은 전체 분류 12개와 출하 8개 각각에 3,600을 곱해 총 소요 초로 나눴다. '
        '재공품은 성형 시작부터 최종 분류 완료까지의 공정 내 개수를 시간 가중 평균했다. '
        '세 공정 동시 가동은 성형, 아크, 카메라 스캔이 동시에 진행된 시간이다. 두 공정의 중첩은 별도로 변했다.','',
        '| 복합 장애 병렬 가동 | 기존 (초) | 개선 (초) |','|---|---:|---:|']
    for k,label in [('form_arc','성형·아크'),('form_scan','성형·스캔'),('arc_scan','아크·스캔'),('form_arc_scan','세 공정')]:
        lines.append(f"| {label} | {a['overlap_seconds'][k]:.1f} | {b['overlap_seconds'][k]:.1f} |")
    lines+=['','## 복합 장애에서의 설비 가동률과 공정 대기','',
        '각 설비의 동작 초를 첫 판재 성형 개시부터 최종 랙 분류 후 복귀까지의 전체 초로 나눴다. '
        '정지·고장 구간도 분모에 포함했다. 차이는 반올림 전 수치로 계산했다. 차량 가동은 빈차 및 적재 주행을 합산했다. 정차한 차량의 적재 대기는 제외했다. '
        '아크와 용접 로봇은 동시에 집계될 수 있다.','',
        '| 설비 | 기존 (%) | 개선 (%) | 차이 (%p) | 개선 동작 (초) |','|---|---:|---:|---:|---:|']
    for k,label in kpi.RESOURCE.items():
        x,y=a['resources'][k],b['resources'][k]
        lines.append(f"| {label} | {x['utilization_pct']:.2f} | {y['utilization_pct']:.2f} | "
                     f"{y['utilization_pct']-x['utilization_pct']:+.2f} | {y['busy_s']:.1f} |")
    lines+=['','소재가 해당 공정에 들어가기 전 기다린 시간을 집계했다. 0초인 건도 포함했다. '
        '첫 판재 성형 시작에 12장을 모두 주문한 것으로 가정했다. 재용접은 동일한 소재로 계속 추적했다.','',
        '| 공정 | 건수 | 기존 평균 (초) | 개선 평균 (초) | 차이 (초) | 개선 최대 (초) |',
        '|---|---:|---:|---:|---:|---:|']
    for k,label in kpi.STAGE.items():
        x,y=a['waits'][k],b['waits'][k]
        lines.append(f"| {label} | {x['count']} | {x['mean_s']:.3f} | {y['mean_s']:.3f} | "
                     f"{y['mean_s']-x['mean_s']:+.3f} | {y['max_s']:.3f} |")
    lines+=['','## 장애 확률과 복구 시간 변화','',
        "02번 첫 검사 종료에 AMR A 배터리 부족 60초, 06번 클램프 해제에 용접 로봇 정지 30초, "
        "07번 재검사 시작에 성형기 정지 45초를 각각 적용했다. 두 정책에 같은 공정 기준 시점과 같은 정지 길이를 사용했다. "
        "장애 최초 통지의 복귀 예상 오차는 순서대로 −12초, +12초, −12초다. 12초 뒤 갱신한 시각으로 계획을 수정했다.",'',
        "장애별 독립 발생 확률 5개와 정지 시간 배율 3개를 조합했다. 정지 길이는 ±3% 균일 변동을 주었다. "
        "조건별로 같은 30개 시드에서 개선값과 기존값의 차이를 계산했다. 평균 차이의 95% 구간은 각 조건에서 시드 쌍을 10,000회 복원추출한 백분위 구간이다. "
        "처리량 변화율은 기존 평균 시간과 개선 평균 시간의 비율에서 1을 빼고 100을 곱했다.",'',
        '| 발생 확률 | 시간 배율 | 평균 소요 차이 (초) | 95% 구간 (초) | 평균 재공품 차이 | 처리량 변화 (%) |',
        '|---:|---:|---:|---:|---:|---:|']
    for t in r['matrix']:
        lines.append(f"| {t['p']:.0%} | {t['scale']:.2f} | {t['delta_s']:+.2f} | "
            f"[{t['ci_low_s']:.2f}, {t['ci_high_s']:.2f}] | {t['delta_mean_wip']:+.3f} | {t['gain_pct']:+.3f} |")
    lines+=['',f"총 {c['pairs']}쌍 중 생산 시간 단축 {c['n_faster']}쌍, 평균 재공품 감소 {c['n_lower_wip']}쌍, "
        f"용접 대기 감소 {c['n_lower_weld_idle']}쌍, 세 공정 동시 가동 시간 동일 {c['n_unchanged_overlap']}쌍이었다. "
        f"별도 고정 조합 24쌍 중 {c['n_exact_faster']}쌍에서 생산 시간이 단축됐다.",'',
        f"시드 시험의 서로 다른 장애 입력은 {c['distinct_trial_traces']}개다. 고정 조합까지 포함하면 {c['distinct_traces']}개다. "
        "동일한 장애 입력은 한 번 계산하고 추적 파일을 공유했다. 450쌍은 독립 주문 450건이 아니다. "
        "독립 주문 묶음은 1개이며 같은 30개 시드를 15개 조건에서 반복했다. "
        "재용접 간격이 같은 검사 기록을 사용했으므로 불규칙한 결함 순서, 장기 가동률, 실물 설비의 안전성까지 일반화할 수 없다.",'',
        '## 재현 방법과 기록','',
        "FDW-Buffer 폴더에서 fdw-ops-edit을 PYTHONPATH에 추가하고 NumPy가 있는 Python 환경으로 다음 명령을 실행한다. "
        "기존 결과를 보호하기 위해 출력 경로는 새 폴더만 허용한다.",'',
        '~~~sh','python -B tools/study.py comparison','~~~','',
        "기존 적응형의 복합 장애 일정은 [입력 원본](../input/adaptive.json)과 바이트 단위로 일치했다. "
        f"SHA-256은 {c['prior_sha256']}이다. 기존 방식의 파일명은 baseline.json, 개선 방식은 adaptive.json이다. "
        "양쪽 모두 같은 시도별 검사값, 장비, 성형 시간, 로봇 동작, 빈차 주행을 사용했다. "
        "작업시간 차이는 네 차례 적재 회송의 첫 이동 구간에서만 허용했다. "
        "시계는 120 Hz이며 원시 기록의 첫 성형 시작은 −3,312틱이다. "
        "이 표는 CPU 일정 비교 결과다. Isaac Sim 물리 측정과 별도로 집계했다.",'',
        '[실험 설계](../input/design.json) · [전체 지표](metrics.json) · [정책별 비교](scenarios.csv) · '
        '[회송 효과 분리](ablation.csv) · [재용접품 회송](returns.csv) · [용접 로봇](weld.csv) · '
        '[설비](resources.csv) · [대기](waits.csv) · [판재](parts.csv) · [시도](attempts.csv) · '
        '[복구](faults.csv) · [조건 평균](matrix.csv) · [시드별 결과](trials.csv) · [고정 조합](exact.csv) · '
        '[이벤트 추적](traces/) · [체크섬](SHA256SUMS)','']
    return '\n'.join(lines)


def chart(r):
    a,b = r['baseline'],r['adaptive']
    old,new_color,ink,muted = '#936036','#087166','#102F43','#4A6271'
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="860" viewBox="0 0 1110 860">',
        '<title>복합 장애 조건에서의 용접 대기와 공급 포크 점유 비교</title>',
        '<rect width="1110" height="860" fill="#F8FBFC"/>',
        '<g font-family="Malgun Gothic, Noto Sans KR, sans-serif">']
    def text(x,y,s,size=16,fill=ink,w=400,at='start'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{w}" text-anchor="{at}">{s}</text>')
    def bar(x,y,width,height,color):
        if width>0:
            parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" rx="2" fill="{color}"/>')
    text(45,46,'재용접 회송과 공급 버퍼',26,ink,700)
    text(45,77,'판재 12장  ·  재용접 4회  ·  장애 3종 순차 발생  ·  이산사건 시뮬레이션',16,muted)
    for x,name,color in ((760,'기존 적응형',old),(915,'회송·공급 개선',new_color)):
        bar(x,35,18,12,color)
        text(x+25,47,name,16,ink,600)
    bar(45,99,1020,1,'#CAD7DE')
    text(45,137,'용접 로봇의 공정 중 대기',21,ink,700)
    text(1065,136,'구간별 합계  /  초',15,muted,400,'end')
    for i,(k,title) in enumerate([('repair_arrival_s','재용접품 도착'),('fresh_arrival_s','신규 소재 도착'),('jig_wait_s','지그 위 파지')]):
        y=166+i*62
        text(45,y+17,title,17)
        for j,(m,col) in enumerate(((a,old),(b,new_color))):
            width=665*m[k]/270
            bar(204,y+j*17,width,12,col)
            text(217+width,y+12+j*17,f"{m[k]:.1f}",15,col,600)
        text(1065,y+17,f"{b[k]-a[k]:+.1f}초",18,ink,600,'end')
    bar(45,352,1020,1,'#CAD7DE')
    text(45,393,'판재별 공급 포크 대기',21,ink,700)
    text(1065,393,'성형 완료부터 공급 시작까지  /  초',15,muted,400,'end')
    for val in (0,100,200,300):
        y=680-val*.8
        bar(87,y,975,1,'#D8E3E9')
        text(76,y+5,val,14,muted,400,'end')
    for i,(q,z) in enumerate(zip(a['parts'],b['parts'],strict=True)):
        x=126+i*81.5
        for j,(p,col) in enumerate(((q,old),(z,new_color))):
            h=p['fork_hold_s']*.8
            bar(x-27+28*j,680-h,25,h,col)
        text(x,706,q['part_id'][-2:],16,ink,600,'middle')
        for j,(p,col) in enumerate(((q,old),(z,new_color))):
            text(x,732+21*j,f"{p['fork_hold_s']:.1f}",15,col,600,'middle')
    text(42,732,'기존',14,old,600)
    text(42,753,'개선',14,new_color,600)
    bar(45,776,1020,1,'#CAD7DE')
    text(45,812,f"평균 재공품   {a['mean_wip']:.3f} → {b['mean_wip']:.3f}개      |      "
        f"평균 포크 대기   {a['fork_mean_s']:.2f} → {b['fork_mean_s']:.2f}초      |      "
        f"총 소요   {a['duration_s']:,.1f} → {b['duration_s']:,.1f}초",17,ink,600)
    parts.append('</g></svg>')
    return '\n'.join(parts)


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    logs=out/'traces'
    logs.mkdir()
    cache={}
    def run(fs):
        name='_'.join(str(fs.get(k,0)) for k in names)
        if name not in cache:
            try:
                ms,ds=run_pair(fs)
                packed=encode(dict(input_ticks=fs,baseline=ds[0],adaptive=ds[1],baseline_updates=ms[0]['updates'],
                                      updates=ms[1]['updates']))
                (logs/(name+'.json.gz')).write_bytes(gzip.compress(packed,compresslevel=2,mtime=0))
                cache[name]=score(ms)
            except Exception as exc:
                save(out/'failure.json',dict(ticks=fs,error=repr(exc)))
                raise
        return dict(trace=name,events=len(fs),**cache[name])
    pairs={'clean':('clean','jit'),'battery':('battery_baseline','battery_adaptive'),
           'robot':('robot_baseline','robot_adaptive'),'machine':('machine_baseline','machine_adaptive'),
           'combined':('baseline','adaptive')}
    result={}
    for case,keys in pairs.items():
        fs={k:v for k,v in new.OUTAGES.items() if k==case or case=='combined'}
        ms,ds=run_pair(fs)
        for key,m,d in zip(keys,ms,ds):
            save(out/(key+'.json'),d)
            if key=='baseline':
                require(sha(out/'baseline.json')==PINNED['adaptive.json'],'prior reference mismatch')
            result[key]=m
    ablated,trace=ablation()
    require({k for k,v in ds[1].items() if trace[k]!=v}=={'forming'}, 'non-forming actions changed')
    save(out/'route_only.json',trace)
    result['route_only']=ablated
    kpi.PAIRS=pairs
    kpi.save_tables(result,out)
    kpi.save_csv(out/'weld.csv',(dict(policy=k,**s) for k,m in result.items() for s in m['weld_ledger']['cycles']))
    kpi.save_csv(out/'returns.csv',(dict(policy=k,**s) for k,m in result.items() for s in m['returns']))
    kpi.save_csv(out/'ablation.csv',(dict(policy=k,**{v:result[k][v] for v in
        ('duration_s','weld_idle_s','repair_arrival_s','mean_wip','fork_mean_s','mean_total_queue_s')},
        triple_overlap_s=result[k]['overlap_seconds']['form_arc_scan'])
        for k in ('baseline','route_only','adaptive')))
    exact=[]
    for scale in design['scale']:
        for bits in itertools.product([0,1],repeat=3):
            fs={k:round(v*scale) for (k,v),flag in zip(new.OUTAGES.items(),bits) if flag}
            exact.append(dict(scale=scale,mask=''.join(str(i) for i in bits),**run(fs)))
    kpi.save_csv(out/'exact.csv',exact)
    matrix=[];trials=[]
    for p,scale in itertools.product(design['p'],design['scale']):
        rows=[dict(p=p,scale=scale,seed=seed,**run(stimulus(seed,p,scale))) for seed in design['seeds']]
        trials.extend(rows)
        summary={k:sum(r[k] for r in rows)/len(rows) for k in rows[0] if k not in ('scale','p','seed','trace')}
        summary['gain_pct']=100*(summary['baseline_s']/summary['adaptive_s']-1)
        lo,hi=ci([r['delta_s'] for r in rows])
        extra = {}
        for label in ('mean_wip','weld_idle_s','fork_mean_s','finished_per_h'):
            diffs = [r['new_'+label]-r['base_'+label] for r in rows]
            extra['delta_'+label] = float(np.mean(diffs))
            extra['ci_low_'+label],extra['ci_high_'+label] = ci(diffs)
        matrix.append(dict(p=p,scale=scale,n=len(rows),ci_low_s=lo,ci_high_s=hi,**summary,**extra))
        print(p,scale,round(summary['delta_s'],3),round(summary['gain_pct'],3),len(cache),flush=True)
    result.update(matrix=matrix,checks=dict(distinct_traces=len(cache),pairs=len(trials),unique_seeds=len(design['seeds']),
        exact_controls=len(exact),failures=0,design_sha256=sha(I/'design.json'),prior_sha256=sha(I/'adaptive.json'),
        baseline_sha256=sha(out/'baseline.json'), prior_matched=True, independent_order_lots=1,
        prior_scenario='adaptive', new_scenario='buffer', inputs_sha256=PINNED,
        service_exception=dict(name='BACK_LOADED',before_ticks=4920,after_ticks=4272,count=4),
        n_faster=sum(t['delta_s']<0 for t in trials),
        n_lower_wip=sum(t['new_mean_wip']<t['base_mean_wip'] for t in trials),
        n_lower_weld_idle=sum(t['new_weld_idle_s']<t['base_weld_idle_s'] for t in trials),
        n_unchanged_overlap=sum(t['overlap_s']==t['base_overlap_s'] for t in trials),
        n_exact_faster=sum(t['delta_s']<0 for t in exact),
        distinct_trial_traces=len({t['trace'] for t in trials}),
        source_sha256={Path(p).name:sha(p) for p in (__file__, prior.__file__, new.__file__,
              prior.auto_fleet.__file__, new.auto_fleet.__file__, prior.auto_line.__file__, audit.__file__,
              prior.dispatch.__file__, prior.runtime12.__file__, kpi.__file__, prev.__file__)},
        python=sys.version, platform=platform.platform(), numpy=np.__version__,
        command='python -B tools/study.py OUTPUT',generator='paired CPU event replay'))
    result['policy_pairs']=pairs
    result['case_deltas']={case:kpi.delta(result[a],result[b]) for case,(a,b) in pairs.items()}
    kpi.save_csv(out/'matrix.csv',matrix)
    kpi.save_csv(out/'trials.csv',trials)
    save(out/'metrics.json',result)
    (out/'comparison.md').write_bytes(report(result).encode())
    (out/'comparison.svg').write_bytes(chart(result).encode())
    files=sorted(p for p in out.rglob('*') if p.is_file())
    (out/'SHA256SUMS').write_bytes(''.join(sha(p)+'  '+p.relative_to(out).as_posix()+'\n' for p in files).encode())
    print(json.dumps(result['checks'],indent=1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
