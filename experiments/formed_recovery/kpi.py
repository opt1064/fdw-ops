"""Independent event accounting for the continuous 12-sheet recovery experiment.

Read exported event logs, never the planner or a predicted summary.  Reuse
the published work-versus-reservation definitions from formed_auto, then
check intersections, full-clock conservation and paired experimental inputs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('formed_auto_metrics', BASE/'formed_auto'/'metrics.py')
prev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prev)
HZ, START = prev.HZ, prev.START
RESOURCE, STAGE = prev.RESOURCE, prev.STAGE
require, key, interval = prev.require, prev.key, prev.interval
CORE = ('clean', 'jit', 'baseline', 'recovery')
NAMES = dict(clean='정상 기존', jit='정상 개선', baseline='장애 기존', recovery='장애 개선')
HEAD = dict(duration_s=('소요 시간', '초'), finished_per_h=('최종 분류량', '개/시간'),
            accepted_per_h=('양품 생산량', '개/시간'), mean_lead_s=('주문부터 완료', '초/장'),
            mean_after_start_s=('성형 시작부터 완료', '초/장'),
            mean_in_process_queue_s=('성형 시작 이후 누적 대기', '초/장'),
            mean_total_queue_s=('투입 전 포함 누적 대기', '초/장'),
            mean_wip=('평균 공정 내 재공품', '개'), peak_wip=('최대 공정 내 재공품', '개'),
            avg_fork_occupancy=('공급 전 포크 대기 점유율', '%'))


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def paired_identity(log):
    """Immutable facts. Reallocation, planned lead times and new routes remain free."""
    items = []
    for row in log['orders']:
        d = row['decision']
        score, gap = d['score'], d['gap_mm']
        require(type(gap) is int and 0 <= gap <= 525 and
                math.isclose(score, max(0., 1. - gap / 100.), abs_tol=1.e-9),
                'score differs from optical observation')
        verdict = 'PASS' if score >= .85 else 'REWORK' if score >= .65 else 'FAIL'
        require(d['verdict']==verdict, 'incorrect threshold result')
        items.append((*key(row), gap, score, verdict, d['rack']))
    return sorted(items)


def check_carriers(log):
    """Check dock continuity independently from the planner's bid and route costs."""
    at = dict(A='stock', B='berth')
    moves = dict(ENTER_STOCK=('berth','stock',2268), SUPPLY_TRANSPORT=('stock','weld',3396),
                 TRANSPORT=('weld','inspect',3984), BACK_EMPTY=('inspect','weld',3984),
                 BYPASS_STOCK=('inspect','stock',8016), BACK_STOCK=('weld','stock',3396))
    rows = sorted((s for s in log['sequence'] if s.get('carrier')), key=lambda s:s['begin'])
    for r in rows:
        p,g,v = r['phase'],r['group'],r['carrier']
        motion = moves.get(p)
        if p=='BACK_LOADED':
            motion = ('inspect','bay',4920) if at[v]=='inspect' else ('bay','weld',588)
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


def inventory(log, data):
    """Integrate actual WIP on the common clock. Delayed forming is still raw-stock wait."""
    release = {f['part_id']:f['begin'] for f in log['forming']}
    terminals = {r['part_id']:r['end'] for r in log['sequence'] if
                 r['group']=='SORT' and r['phase']=='RETRACT_OPEN'}
    stock = Counter()
    for p,t in release.items():
        stock[t]+=1
        stock[terminals[p]]-=1
    cursor,balance,peak,area=START,0,0,0
    for t,d in sorted(stock.items()):
        area += balance*(t-cursor)
        cursor=t
        balance+=d
        require(0 <= balance <= len(release), 'inventory accounting error')
        peak=max(balance,peak)
    elapsed=log['end']-START
    require(not balance and cursor==log['end'], 'missing terminal placement')
    require(area==sum(round(HZ*p['after_start_s']) for p in data['parts']),
            'inventory differs from integrated per-part lead time')
    supplies={s['part_id']:s['begin'] for s in log['sequence'] if s['phase']=='INFEED_SETTLE'}
    for part in data['parts']:
        p=part['part_id']
        gap=supplies[p]-(release[p]-START)
        require(gap>=2*HZ if release[p]!=START else gap==0,'insufficient fork settling window')
        part.update(form_begin_s=(release[p]-START)/HZ,form_end_s=(release[p]-2*START)/HZ,
                    supply_begin_s=(supplies[p]-START)/HZ, fork_hold_s=gap/HZ)
    total_wait=sum(round(HZ*q['total_s']) for q in data['waits'].values())
    total_lead=sum(round(HZ*p['lead_s']) for p in data['parts'])
    total_service=sum(round(HZ*p['service_s']) for p in data['passes'])
    require(total_lead==total_wait+total_service,'order clock not conserved')
    n=data['completed']
    fork=data['resources']['feeder']['blocked_by_phase_s'].get('ON_FORK',0.)
    require(round(fork*HZ)==sum(round(p['fork_hold_s']*HZ) for p in data['parts']),
            'fork time not conserved')
    data.update(mean_wip=area/elapsed, peak_wip=peak, mean_total_queue_s=total_wait/n/HZ,
                avg_fork_occupancy=100*fork/data['duration_s'], fork_wait_s=fork,
                mean_service_s=total_service/n/HZ)
    for k,stat in data['waits'].items():
        require(stat['count']==dict(raw=n,infeed=n,rework=data['reworks']).get(k,data['inspections']),
                'incorrect denominator '+k)

CASES = dict(battery=('A', 'TUBE_03', 60), robot=('weld_robot', 'TUBE_06', 30), machine=('forming', 'TUBE_10', 45))
CASE_NAMES = dict(battery='AMR A 배터리 부족', robot='용접 로봇 정지', machine='성형 설비 고장',
                  combined='세 장애 모두', clean='정상')
PAIRS = dict(clean=('clean','jit'), **{k:(k+'_baseline',k+'_recovery') for k in CASES},
             combined=('baseline','recovery'))
POLICIES = tuple(p for pair in PAIRS.values() for p in pair)


def overlap(a,b,c,d):
    return max(0,min(b,d)-max(a,c))


def trigger(kind, events):
    """Equal process checkpoint per policy, even when earlier repairs changed wall time."""
    part, att, phase, field = dict(
        battery=('TUBE_02',1,'RGB_SCAN','end'),
        robot=('TUBE_06',1,'UNCLAMP','end'),
        machine=('TUBE_07',2,'RGB_SCAN','begin'))[kind]
    t, = [s[field] for s in events if key(s)==(part,att) and s['phase']==phase]
    return t


def fault_checks(log, data, cases):
    book=defaultdict(list)
    seq=log['sequence']
    for s in prev.split(seq, log.get('staging',[])):
        prev.allocate(book,s)
    for f in log['forming']:
        book['forming'].append((f['begin'],f['end'],'ROLL_FORM',True))
    faults=log.get('faults',[])
    require([f['kind'] for f in faults]==list(cases), 'missing, repeated or reordered fault')
    data['faults']=[]
    off = Counter()
    cursor=START
    for f in faults:
        kind=f['kind']
        res,p,duration=CASES[kind]
        a,b=interval(f)
        require((res,p,duration)==(f['resource'],f['part_id'],(b-a)/HZ)
                and cursor<=a<b<=log['end'] and a==trigger(kind,seq),
                'wrong failure source, checkpoint or duration')
        cursor=b
        require(not any(overlap(a,b,c,d) for c,d,_,_ in book[res]),
                'unavailable resource used during fault '+kind)
        restart=min(c for c,d,_,_ in book[res] if c>=b)
        moving=min(c for c,d,_,active in book[res] if c>=b and active)
        require(f['resume']==restart,'restart does not match first reservation')
        off[res]+=b-a
        if kind=='machine':
            target,=[r for r in log['forming'] if r['part_id']==p]
        else:
            group,phase=('SUPPLY','INFEED_SETTLE') if kind=='battery' else ('DELIVER','PICK_APPROACH')
            target,=[r for r in seq if key(r)==(p,1) and (r['group'],r['phase'])==(group,phase)]
        require(type(f['before']) is int and type(f['after']) is int
                and a<=f['before']<b and f['after']==target['begin'],'replan timing mismatch '+kind)
        require(f['to_carrier']==target.get('carrier'),'incorrect carrier recorded after recovery')
        if kind!='battery':
            require(f['after']>=b, 'premature restart '+kind)
        else:
            job,=[s for s in log['dispatches'] if key(s)==(p,1) and s['kind']=='raw']
            expected='B' if log['adaptive'] else 'A'
            require(job['tick']==a and f['from_carrier']==res and f['to_carrier']==expected,
                    'battery reallocation does not match executed job')
            if log['adaptive']:
                bids={r['carrier']:r for r in job['bids']}
                require(bids['A']['ready_tick']==b and bids['B']['ready_tick']==a and
                        bids['B']['cost_s']<bids['A']['cost_s'],'unavailable AMR bids')
                require(any(s['phase']=='BYPASS_STOCK' and s['carrier']=='B' and
                            s['begin']==a and s['end']==f['after'] for s in seq),
                        'missing bypass to supply station')
        data['faults'].append(dict(f, duration_s=duration,elapsed_onset_s=(a-START)/HZ,
                                  elapsed_clear_s=(b-START)/HZ,
                                  resource_reused_s=(restart-START)/HZ,
                                  resource_motion_s=(moving-START)/HZ,
                                  after_clear_until_active_s=(moving-b)/HZ,
                                  rescheduled_by_s=(f['after']-f['before'])/HZ,
                                  action_s=(f['after']-START)/HZ))
    for k,r in data['resources'].items():
        # Downtime is an independent availability mask. Do not count it twice
        # as both additional occupied time and extra elapsed production time.
        r['downtime_s']=off[k]/HZ
        r['available_s']=data['duration_s']-r['downtime_s']
        require(r['busy_s']<=r['available_s']+1.e-8,'active longer than available')
        r['availability_pct']=100*r['available_s']/data['duration_s']
        r['utilization_available_pct']=100*r['busy_s']/r['available_s'] if r['available_s'] else None


def service_key(log):
    """Compare all non-travel operations plus loaded transport, even resets and repairs."""
    return sorted((*key(r),r['group'],r['phase'],r['end']-r['begin'])
                  for r in prev.split(log['sequence'],log.get('staging',[]))
                  if r['phase'] not in prev.EMPTY)


def analyze(log, cases=()):
    data=prev.analyze(log)
    require(log['n']==12 and data['completed']==12 and data['inspections']==16 and
            (data['passed'],data['failed'],data['reworks'])==(8,4,4), 'incorrect 12-sheet disposition trace')
    paired_identity(log)
    check_carriers(log)
    inventory(log,data)
    fault_checks(log,data,cases)
    return data


def subtract(old, new):
    return {k:new[k]-v for k,v in old.items() if type(v) in (int,float) and type(new[k]) in (int,float)}


def delta(old, new):
    change=subtract(old,new)
    for family in ('resources','waits'):
        change[family]={k:subtract(o,new[family][k]) for k,o in old[family].items()}
    for key_in,key_out,sign in [('duration_s','duration_reduction_pct',-1),
                                ('finished_per_h','throughput_gain_pct',1),
                                ('accepted_per_h','good_gain_pct',1)]:
        change[key_out]=sign*100*change[key_in]/old[key_in]
    return change


def check_prefix(reference, test, fault):
    """No change to commands that started before the alarm, even when still active."""
    for series,clock in [('forming','begin'),('sequence','begin'),('dispatches','tick'),('orders','tick')]:
        def prefix(log):
            return [e for e in log[series] if e[clock]<fault['begin']]
        require(prefix(reference)==prefix(test),'earlier decisions changed in '+series)


def check_preplans(logs):
    require(logs['clean']['sequence']==logs['jit']['sequence'] and
            logs['clean']['dispatches']==logs['jit']['dispatches'],
            'nominal release test changed active work')
    for name,log in logs.items():
        mode=log.get('adaptive')
        require(log['scenario']==name and log['policy']=='dynamic' and
                mode is (name=='jit' or name.endswith('recovery')) and
                log['buffer_ticks']==(2*HZ if mode else None), 'unexpected scenario '+name)
        reference=logs['jit' if mode else 'clean']
        if log['faults']:
            check_prefix(reference,log,log['faults'][0])
        if len(log['faults'])>1:
            check_prefix(logs['battery_'+name],log,log['faults'][1])
        for f in log['faults']:
            p=f['part_id']
            if f['kind']=='machine':
                target,=[s for s in reference['forming'] if s['part_id']==p]
            else:
                phase='INFEED_SETTLE' if f['kind']=='battery' else 'PICK_APPROACH'
                target,=[s for s in reference['sequence'] if key(s)==(p,1) and s['phase']==phase]
            # These checkpoints are relative to the current plan. Earlier
            # faults shift the absolute clock but preserve the original slack.
            relative=target['begin']-trigger(f['kind'],reference['sequence'])
            require(f['before']-f['begin']==relative and f['from_carrier']==target.get('carrier'),
                    'incorrect prefault task or slack')


def compare(logs):
    require(set(logs)==set(POLICIES),'missing or extra schedules')
    ref=logs['clean']
    ident=paired_identity(ref)
    service=service_key(ref)
    results={}
    differences={}
    for case,pair in PAIRS.items():
        cases=tuple(CASES) if case=='combined' else () if case=='clean' else (case,)
        for name in pair:
            log=logs[name]
            data=analyze(log,cases)
            require(ident==paired_identity(log), 'unmatched material or inspection trace '+name)
            require(service_key(log)==service,'unmatched common service times '+name)
            results[name]=data
        a,b=[results[name] for name in pair]
        differences[case]=delta(a,b)
    check_preplans(logs)
    results['delta']=differences['combined']
    results['case_deltas']=differences
    results['policy_pairs']={k:list(v) for k,v in PAIRS.items()}
    results['recovery_vs_clean']=delta(results['clean'],results['recovery'])
    results['scope']='Paired 12-sheet discrete-event comparisons at common process checkpoints.'
    results['checks']=dict(plates=12,inspections=16,clock_hz=HZ,clock_start=START,
                           case_count=len(PAIRS),schedule_count=len(logs),independent_replications=1,
                           service_hash=hashlib.sha256(json.dumps(service).encode()).hexdigest(),
                           trace_hash=hashlib.sha256(json.dumps(ident).encode()).hexdigest())
    return results


def save_csv(path,rows):
    rows=list(rows)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_tables(result,out):
    names=[(case,policy) for case,pair in PAIRS.items() for policy in pair]
    for area,labels,fields in (
        ('resources',RESOURCE,'busy_s blocked_s idle_s occupied_s utilization_pct occupancy_pct downtime_s available_s availability_pct utilization_available_pct'),
        ('waits',STAGE,'count mean_s max_s total_s')):
        save_csv(out/(area+'.csv'),(dict(case=case,policy=name,name=k,label=title,
                   **{f:result[name][area][k][f] for f in fields.split()})
                 for case,name in names for k,title in labels.items()))
    save_csv(out/'attempts.csv',(dict(case=case,policy=name,
            **{k:v for k,v in p.items() if k!='wait_s'},
            **{'wait_'+k+'_s':p['wait_s'].get(k,'') for k in STAGE})
            for case,name in names for p in result[name]['passes']))
    save_csv(out/'scenarios.csv',(dict(case=case,policy=name,
            **{k:result[name][k] for k in ('completed','passed','failed','inspections','reworks',*HEAD)},
            **{k+'_trips':result[name]['trips'][k]['total'] for k in 'AB'},
            **{k+'_pct':result[name]['resources'][k]['utilization_pct'] for k in RESOURCE},
            **{k+'_wait_s':result[name]['waits'][k]['mean_s'] for k in STAGE})
            for case,name in names))
    save_csv(out/'faults.csv',(dict(case=case,policy=name,
            **{k:f.get(k) for k in ('kind','resource','part_id','begin','end','before','after',
              'from_carrier','to_carrier','resume','duration_s','elapsed_onset_s','elapsed_clear_s',
              'rescheduled_by_s','action_s','resource_reused_s','resource_motion_s',
              'after_clear_until_active_s')}) for case,name in names for f in result[name]['faults']))
    save_csv(out/'parts.csv',(dict(case=case,policy=name,**p)
                              for case,name in names for p in result[name]['parts']))

def fmt(v,digits=2,sign=False):
    show_sign='+' if sign and round(v,digits) else ''
    return f'{v if round(v,digits) else 0:{show_sign},.{digits}f}'.replace('-', '−')


def comparison(result):
    clean,jit,a,b=[result[k] for k in CORE]
    diff=result['delta']
    hold_b=diff['waits']['raw']['mean_s']
    gap=result['recovery_vs_clean']
    def change(value,unit,digits=2):
        if not round(value,digits):
            return "변하지 않았다"
        return fmt(abs(value),digits)+unit+(" 줄었다" if value<0 else " 늘었다")
    head=['# 판재 12장 연속 생산의 성형 투입 시점과 장애 복구 비교','',
          f"**세 장애를 모두 적용하면 판재 12장의 생산 시간이 {a['duration_s']:,.1f}초에서 {b['duration_s']:,.1f}초로 "
          f"{change(diff['duration_s'],'초',1)}.** "
          f"시간당 최종 분류량은 {a['finished_per_h']:.3f}개에서 {b['finished_per_h']:.3f}개로 "
          f"{change(diff['throughput_gain_pct'],'%',3)}. "
          f"장애가 없는 기존 운전과 비교하면 생산 시간은 {fmt(gap['duration_s'],1,True)}초, "
          f"시간당 최종 분류량은 {fmt(gap['throughput_gain_pct'],2,True)}% 차이였다.",'',
          '두 정책 모두 최종 출하 8개, 격리 4개로 끝났다. 01·04·07·10번의 재용접 4회는 추가 생산량에서 제외했다. '
          '모든 표는 같은 12장 주문과 16회 검사 기록을 사용한 이산사건 시뮬레이션 결과다.','',
          '![정상 및 장애 조건에서의 처리량, 설비별 가동률과 대기시간](comparison.svg)','',
          '## 비교 조건','',
          '- 기존 정책은 원래의 선행 성형과 동적 배차를 사용한다. 장애 발생 시 이미 선택한 차량을 유지하고 가용 시점까지 관련 작업을 보류한 뒤 후속 일정을 다시 계산한다.',
          '- 개선 정책의 첫 장은 기존과 같은 시각에 투입한다. 2장째부터 공급 예정 시각에서 성형 27.6초와 안착 여유 2초를 뺀 시점에 투입한다. '
          '배터리 경보가 오면 두 AMR의 가용 시점과 도크 동선을 다시 비교한다. 이미 시작한 성형은 유지한다.',
          '- 정상과 단일 장애 3종, 복합 장애까지 5개 조건을 각 정책에 적용했다. 두 정책 모두 같은 검사 간극, 작업시간, 적재 주행시간, AMR 두 대, 용접·검사 로봇 각 한 대를 사용했다.',
          '- 경보 시점은 공정 기준이다. 02번 첫 검사 종료 시 A를 60초 동안 사용할 수 없고, 06번 클램프 해제 직후 용접 로봇을 30초 정지한다. '
          '07번 재검사 시작 시 성형 설비를 45초 정지한다. 앞선 복구에 따라 경보 발생까지 경과한 시간은 달라질 수 있다.','',
          '## 생산량과 대기','',
          '차이 열은 개선값에서 기존값을 뺀 결과다. 비율의 차이는 %p로 표시한다.','',
          '| 지표 | 정상 기존 | 정상 개선 | 장애 기존 | 장애 개선 | 복합 장애 차이 |',
          '|---|---:|---:|---:|---:|---:|']
    for k,(label,unit) in HEAD.items():
        digits=0 if k=='peak_wip' else 3 if k.endswith('_per_h') else 2
        vals=[fmt(result[name][k],digits) for name in CORE]
        head.append('| '+' | '.join([label+' ('+unit+')',*vals,fmt(diff[k],digits,True)])+' |')
    head.extend(['',
        f"정상 조건의 공급·도킹 대기는 {clean['waits']['infeed']['mean_s']:.2f}초에서 "
        f"{jit['waits']['infeed']['mean_s']:.2f}초로 변했다. "
        '이후의 작업과 완료 시각은 같았다. 성형을 늦춘 만큼 판재가 원자재 상태로 대기해 공급 포크를 점유하는 시간이 줄었다.','',
        f"복합 장애에서는 성형 시작 후 대기가 장당 {change(diff['mean_in_process_queue_s'],'초')}. "
        f"투입 전 대기는 장당 {change(hold_b,'초')}. "
        f"두 구간을 합치면 장당 **{change(diff['mean_total_queue_s'],'초')}**. "
        f"주문부터 완료까지는 장당 평균 직접 처리시간 {b['mean_service_s']:.1f}초와 두 대기의 합이다.",'',
        '## 장애별 비교','',
        '| 조건 | 기존 소요 (초) | 개선 소요 (초) | 소요 차이 (초) | 기존 분류 (개/시간) | 개선 분류 (개/시간) | 개선 양품 (개/시간) | 양품 변화 (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for case,(left,right) in PAIRS.items():
        x,y=result[left],result[right]
        d=result['case_deltas'][case]
        head.append(f"| {CASE_NAMES[case]} | {x['duration_s']:,.1f} | {y['duration_s']:,.1f} | "
                    f"{fmt(d['duration_s'],1,True)} | {x['finished_per_h']:.3f} | "
                    f"{y['finished_per_h']:.3f} | {y['accepted_per_h']:.3f} | {fmt(d['good_gain_pct'],3,True)} |")
    head.extend(['','## 복합 장애에서 재계획한 작업 시각','',
          '첫 성형 시작을 0초로 잡았다. 지연은 장애 직전 계획에 비해 대상 작업이 늦게 시작한 시간이다. '
          '자원 재사용은 복귀 후 첫 예약이고 첫 동작은 해당 자원이 직접 작업을 시작하는 시각이다.','',
          '| 정책 | 장애 | 대상 작업 | 발생 | 해제 | 경보 직전 계획 | 변경 후 | 지연 | 자원 재사용 | 첫 동작 |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for name in ('baseline','recovery'):
        for f in result[name]['faults']:
            job=dict(battery='03번 공급 '+f['to_carrier'] if f['kind']=='battery' else '',
                     robot='06번 픽업',machine='10번 성형')[f['kind']]
            vals=[NAMES[name],CASE_NAMES[f['kind']],job,fmt(f['elapsed_onset_s'],1),fmt(f['elapsed_clear_s'],1),
                  fmt((f['before']-START)/HZ,1),fmt(f['action_s'],1),fmt(f['rescheduled_by_s'],1,True),
                  fmt(f['resource_reused_s'],1),fmt(f['resource_motion_s'],1)]
            head.append('| '+' | '.join(vals)+' |')
    def op(q,p):
        return next(e for e in q['passes'] if (e['part_id'],e['attempt'])==(f'TUBE_{p:02d}',1))
    def part(q,p):
        return next(e for e in q['parts'] if e['part_id']==f'TUBE_{p:02d}')
    head.extend(['',
        f"- 배터리 경보와 함께 B가 우회 공급에 출발했다. 03번 공급 지연은 {a['faults'][0]['rescheduled_by_s']:.1f}초에서 "
        f"{b['faults'][0]['rescheduled_by_s']:.1f}초로 줄었다. A는 복귀 후 01번 재용접품을 받아 검사대로 운반했다.",
        f"- 두 정책 모두 용접 로봇 정지로 06번 픽업 시작이 {b['faults'][1]['rescheduled_by_s']:.1f}초씩 늦어졌다. "
        f"이미 성형을 시작한 07번은 개선 정책에서도 포크 위에서 {part(b,7)['fork_hold_s']:.1f}초 기다렸다.",
        f"- 10번 성형은 개선 정책에서 기존 계획보다 {b['faults'][2]['rescheduled_by_s']:.1f}초 늦게 시작했다. "
        '성형 설비 단독 고장 조건에서는 두 정책의 최종 완료 시간이 같았다.',
        f"- 11번의 검사 이송 대기는 {op(a,11)['wait_s']['outbound']:.1f}초에서 "
        f"{op(b,11)['wait_s']['outbound']:.1f}초로 길어졌다. "
        f"11번의 완료 시각 차이는 {fmt(part(b,11)['lead_s']-part(a,11)['lead_s'],1,True)}초였다. "
        '12번 공급은 한 대의 우회 대신 두 대가 동시에 빈차로 복귀해 '
        f"{part(a,12)['supply_begin_s']:,.1f}초에서 {part(b,12)['supply_begin_s']:,.1f}초로 앞당겨졌다. "
        '복합 장애의 효과는 개별 장애의 차이를 단순 합산해 설명할 수 없다.','',
        '## 설비별 가동률','',
        '가동률은 실제 작업 구간을 전체 소요 시간으로 나눈 값이다. 장애 시간은 분모에 포함한다. 정지 열은 유휴 시간 중 장애로 사용하지 못한 시간이다. '
        '정지 예약, 지그 고정, 촬영 중 로봇 대기, AMR 적재 대기는 가동에서 제외한다. '
        'AMR은 빈차와 적재 주행을 합산하고 아크는 용접 동작과 별도로 집계한다. 여러 설비가 함께 동작하므로 가동률을 합산하지 않는다.','',
        '| 설비 | 정상 기존 (%) | 정상 개선 (%) | 장애 기존 (%) | 장애 개선 (%) | 차이 (%p) | 기존 작업 (초) | 개선 작업 (초) | 정지 (초) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for k,title in RESOURCE.items():
        rows=[result[n]['resources'][k] for n in CORE]
        cells=[title,*[fmt(x['utilization_pct']) for x in rows],fmt(diff['resources'][k]['utilization_pct'],2,True),
               fmt(rows[2]['busy_s'],1),fmt(rows[3]['busy_s'],1),fmt(rows[3]['downtime_s'],1)]
        head.append('| '+' | '.join(cells)+' |')
    head.extend(['',
        '복합 장애에서는 두 AMR이 각 16건씩 맡았다. 개선 정책은 각각 공급 6건, 검사 이송 8건, 재용접 회송 2건이다. '
        '용접·검사 로봇의 작업량은 같아 가동률 차이는 총 소요 시간에서 발생했다.','',
        '## 공정별 평균 대기','',
        '해당 작업이 시작되기 직전의 유휴 간격을 다음 공정에 배정하고 0초인 기회도 분모에 포함했다. '
        '검사 이송에는 클램프 해제부터 픽업까지와 적재 후 출발까지의 대기가 포함된다. '
        '재용접 회송은 4회의 재작업만 대상으로 한다. 모든 시간 단위는 초다.','',
        '| 공정 | 건수 | 정상 기존 | 정상 개선 | 장애 기존 | 장애 개선 | 차이 | 장애 개선 최대 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for k,title in STAGE.items():
        rows=[result[n]['waits'][k] for n in CORE]
        cells=[title,str(rows[0]['count']),*[fmt(x['mean_s']) for x in rows],
               fmt(diff['waits'][k]['mean_s'],2,True),fmt(rows[3]['max_s'])]
        head.append('| '+' | '.join(cells)+' |')
    head.extend(['','## 산정 범위와 재현','',
         '- 첫 장 성형 시작부터 마지막 최종 랙 분류 후 복귀까지 120 Hz 정수 시계로 집계했다. '
         '시간당 분류량은 12개, 양품 생산량은 8개를 각각 전체 소요 시간으로 나눠 환산했다. '
         '평균 재공품 수는 각 장의 성형 시작부터 최종 분류 완료까지 걸린 시간을 합산해 전체 소요 시간으로 나눈 값이다. 재용접 도중에는 중복 집계하지 않았다.',
         '- 공통 주문 발생 시점은 최초 성형 시작이다. 장당 대기는 모든 해당 시도의 대기를 합산해 12로 나눈다. '
         '차이는 반올림 전 수치로 계산했다.',
         '- 같은 주문을 열 개 일정에서 재생했다. 독립 표본은 주문 한 건이고 추론 통계나 장기 생산능력을 추정하지 않았다. '
         '배터리와 고장은 정해진 비가용 시간으로 모델링했다. 충전 물리, 실제 기계 고장 및 안전 검증은 평가 범위에 포함하지 않았다.',
         '- 각 일정에서 판재·시도별 검사값, 공정 순서와 소요 시간, 장비 배타성, 차량의 위치 연속성, 장애 중 작업 금지, 복귀 후 첫 재사용 시점과 장별 시간 보존을 확인했다.'])
    if result['checks'].get('original_matched'):
        head.append('- 이전 무인 운전 기록의 모든 필드가 정상 기존 일정과 일치했다. 원본 SHA-256은 `'+result['checks']['original_sha256']+'`이다.')
    head.extend(['',
         '분석 스크립트가 있는 폴더에서 INPUT에 열 개 JSON 파일이 있는 경로를, OUT에 새 결과 경로를 지정한다. '
         '선택 인자 `--reference`는 이전 무인 운전의 원본 dynamic.json을 대조한다.','',
         '```sh','python -B kpi.py INPUT OUT --reference PATH_TO_DYNAMIC_JSON','```','',
         '[전체 지표·입력 해시](metrics.json) · [조건별 비교](scenarios.csv) · [장애](faults.csv) · [설비](resources.csv) · '
         '[공정 대기](waits.csv) · [판재](parts.csv) · [검사 시도](attempts.csv)',''])
    return '\n'.join(head)

def export(result,out):
    spec=importlib.util.spec_from_file_location('recovery_chart',Path(__file__).with_name('recovery_chart.py'))
    svg=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(svg)
    contents={'metrics.json':json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n',
              'comparison.md':comparison(result),
              'comparison.svg':svg.chart(result,RESOURCE,STAGE)}
    out.mkdir(parents=True,exist_ok=True)
    save_tables(result,out)
    for name,text in contents.items():
        (out/name).write_bytes(text.encode('utf-8'))


def run(source,out,reference=None):
    paths={n:source/(n+'.json') for n in POLICIES}
    raw={n:p.read_bytes() for n,p in paths.items()}
    logs={n:json.loads(contents) for n,contents in raw.items()}
    result=compare(logs)
    result['inputs_sha256']={n+'.json':hashlib.sha256(contents).hexdigest() for n,contents in raw.items()}
    if reference:
        original=read(reference)
        require(original and all(logs['clean'][k]==v for k,v in original.items())
                and analyze(original)==result['clean'],'nominal replay differs from original dynamic.json')
        result['checks'].update(original_matched=True,original_sha256=digest(reference))
    export(result,out)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='directory of ten schedules')
    parser.add_argument('output',type=Path,nargs='?',help='report directory (default: source)')
    parser.add_argument('--reference',type=Path,help='prior dynamic.json for an exact replay check')
    args=parser.parse_args()
    result=run(args.source,args.output or args.source,args.reference)
    for case,pair in PAIRS.items():
        old,new=[result[n] for n in pair]
        print(f"{case:<10} {old['duration_s']:.1f} -> {new['duration_s']:.1f} s, "
              f"{old['finished_per_h']:.3f} -> {new['finished_per_h']:.3f}/h")
