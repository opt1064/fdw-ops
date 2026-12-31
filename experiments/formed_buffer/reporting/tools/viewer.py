"""Build an offline viewer and align captured frames to the return and buffer event journal."""
import argparse
import bisect
import csv
from html import escape
import json
import math
from pathlib import Path
from string import Template
from itertools import product

EQUIPMENT = dict(forming='성형 셀', feeder='공급 장치', weld_robot='용접 로봇',
                 inspection_robot='검사 로봇', A='AMR A', B='AMR B', arc='용접 아크', camera='검사 카메라')
STAGES = dict(raw='성형 투입 전', infeed='공급·도킹', weld='용접', outbound='검사 이송',
              inspection='검사대 안착', scan='촬영', sorting='자동 분류', rework='재용접 회송')
HZ = 120
START = -3312
FAULTS = dict(battery='배터리 부족', robot='로봇 정지', machine='성형기 고장')


def load(file):
    return json.loads(file.read_bytes())


def clock(value):
    mm, ss = divmod(int(value), 60)
    return f'{mm:02}:{ss:02}'


def elapsed(value):
    mm,ss=divmod(round(value),60)
    return f'{mm:02}:{ss:02}'


def fault_jumps(marks, timed):
    indices={m['tick']:i for i,m in enumerate(marks)}
    for e in sorted(timed['faults'],key=lambda e:e['begin']):
        i=indices[e['begin']]
        title=FAULTS[e['kind']]
        yield (f'<button data-jump="{i}" aria-label="{title} 영상 이동">'
               f'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m6 4 9 6-9 6Z"/></svg>'
               f'<span>{title}</span><time>{clock(marks[i]["time_s"])}</time></button>')


def chapters(data, duration):
    if not data or data[0]['time_s']!=0:
        raise ValueError('first chapter must start at zero')
    prior, prior_tick = -1, START-1
    for i, row in enumerate(data, 1):
        at = row['time_s']
        tick = row['tick']
        if not (math.isfinite(at) and at > prior and type(tick) is int and
                prior_tick < tick <= round(duration*HZ)+START and row['title'].strip()):
            raise ValueError(f'invalid chapter {i}')
        name = escape(row['title'])
        prior, prior_tick = at, tick
        sim_time = elapsed((tick-START)/HZ)
        yield (f'<button data-at="{at}" data-tick="{tick}" title="{name} · 공정 경과 {sim_time}">'
               f'<b>{i:02}</b><span>{name}</span><time>{clock(at)}</time></button>')


def activity(root, marks, timed):
    events,=(root/'raw').glob('*.events.jsonl')
    with events.open(encoding='utf-8') as f:
        log=[json.loads(line) for line in f]
    if not any(e['event']=='REPORT_SAVED' and e['status']=='PASSED_SIMULATED_FORMED_BUFFER' for e in log):
        raise ValueError('no completed buffer recording')
    with (root/'media/shots.csv').open(encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    at=[float(r['video_s']) for r in records]
    ticks=[int(r['tick']) for r in records]
    stop=round(timed['duration_s']*HZ)+START
    if (not at or at[0]!=0 or ticks[0]!=START or ticks[-1]!=stop or
        any(not math.isfinite(t) for t in at) or
        any(b<=a for s in (ticks,at) for a,b in zip(s,s[1:]))):
        raise ValueError('invalid recording clock')
    frames=dict(zip(ticks,at))
    if any(not math.isclose(frames[m['tick']],m['time_s'],abs_tol=.00001) for m in marks):
        raise ValueError('chapter and frame clocks differ')
    track=dict(form=[],buffer=[],arc=[],scan=[],repair=[],fault=[])
    names=dict(form='롤 성형',buffer='공급 대기',arc='용접 아크',scan='검사 촬영',repair='회송 주행',fault='장애')
    holds={}
    returns={}
    dwell={p['part_id']:round(p['fork_hold_s']*HZ) for p in timed['parts']}
    start={}
    alarms={}
    revised={}
    for e in log:
        tag=e['event']
        if tag=='FORMING_STARTED':
            start[e['part']]=e['tick']
        elif tag=='FORMING_FINISHED':
            p=e['part']
            track['form'].append((start.pop(p),e['tick'],p[-2:]+'번'))
            holds[p]=e['tick']
        elif tag=='PHASE_DONE' and e['phase']=='INFEED_SETTLE':
            p=e['part_id']
            a,b=holds.pop(p),e['begin']
            if b-a!=dwell.pop(p) or b<a:
                raise ValueError('buffer clock discrepancy '+p)
            if b>a:
                track['buffer'].append((a,b,p[-2:]+'번'))
        elif tag=='PHASE_DONE' and e['phase']=='BACK_LOADED':
            ident=(e['part_id'],e['attempt'],e['carrier'])
            returns.setdefault(ident,[]).append((e['begin'],e['end']))
        elif tag=='PHASE_DONE' and e['phase'] in ('WELD','RGB_SCAN'):
            key='arc' if e['phase']=='WELD' else 'scan'
            track[key].append((e['begin'],e['end'],e['part_id'][-2:]+'번'+(' 재작업' if e['attempt']>1 else '')))
        elif tag=='FAULT_DETECTED':
            alarms[e['fault']]=e['tick']
        elif tag=='FORECAST_UPDATED':
            revised[e['fault']]=e
        elif tag=='RESOURCE_READY':
            k=e['fault']
            track['fault'].append((alarms.pop(k),e['tick'],FAULTS[k]))
    for (part,attempt,amr),legs in returns.items():
        legs.sort()
        for a,b in legs:
            if a>=b:
                raise ValueError('invalid return segment')
        # Combine consecutive legs of one loaded trip. Exclude any standstill.
        left,right=legs[0]
        for a,b in legs[1:]:
            if a!=right:
                track['repair'].append((left,right,part[-2:]+'번 AMR '+escape(amr)))
                left=a
            right=b
        track['repair'].append((left,right,part[-2:]+'번 AMR '+escape(amr)))
    track['repair'].sort()
    indices={m['tick']:i for i,m in enumerate(marks)}
    recorded=sorted((f['begin'],f['end'],FAULTS[f['kind']]) for f in timed['faults'])
    if sorted(track['fault'])!=recorded or any(a not in indices for a,b,k in recorded):
        raise ValueError('fault chapters and recorded detection or clear times differ')
    if (start or holds or dwell or alarms or len(returns)!=timed['reworks'] or
        len(track['form'])!=timed['completed'] or
        any(len(track[k])!=timed['inspections'] for k in ('arc','scan'))):
        raise ValueError('incomplete event log')
    if set(revised)!=set(FAULTS):
        raise ValueError('missing maintenance estimate update')
    bars=[]
    def pct(t):
        return 100*(t-START)/(stop-START)
    trips=[]
    for key,intervals in track.items():
        bars.append(f'<span class="track-name">{names[key]}</span><div class="lane" data-kind="{key}">')
        prev=START
        for a,b,part in intervals:
            if not prev<=a<b<=stop:
                raise ValueError(f'invalid {key} interval')
            prev=b
            i=bisect.bisect_left(ticks,a if key=='fault' else a+1)
            if ticks[i]>b:
                if key!='buffer':
                    raise ValueError(f'no frame for {key} interval {a}..{b}')
                bars.append(f'<i style="left:{pct(a):.6f}%;width:{pct(b)-pct(a):.6f}%" '
                            f'data-from="{a}" data-to="{b}" title="{part} 공급 대기 · 구간 내 녹화 장면 없음"></i>')
                continue
            if key=='repair':
                trips.append(f'<button class="action" data-go="{at[i]}" data-trip="{a}">{part} 회송 <span aria-hidden="true">▶</span></button>')
            text=f'{part} {names[key]}' if key!='fault' else part
            title=f'{text} · {elapsed((a-START)/HZ)} ~ {elapsed((b-START)/HZ)} · {(b-a)/HZ:.1f}초'
            bars.append(f'<button style="left:{pct(a):.6f}%;width:{pct(b)-pct(a):.6f}%" data-go="{at[i]}" '
                        f'data-from="{a}" data-to="{b}" title="{title}" aria-label="{title}"></button>')
        bars.append('</div>')
    windows=[]
    for batch in product(track['form'],track['arc'],track['scan']):
        a,b=max(p[0] for p in batch),min(p[1] for p in batch)
        if b>a:
            windows.append((a,b))
    windows.sort()
    witness=''
    candidates=[]
    for a,b in windows:
        i=bisect.bisect_right(ticks,a)
        j=bisect.bisect_right(ticks,b)
        if j>i:
            candidates.append((at[min(j,len(at)-1)]-at[i],-i))
    if candidates:
        i=-max(candidates)[1]
        witness=f'<button class="action" data-go="{at[i]}">세 공정 동시 가동 보기 <span aria-hidden="true">▶</span></button>'
    seconds=sum(b-a for a,b in windows)/HZ
    return dict(trips=''.join(trips),faults=''.join(fault_info(timed,revised,indices)),lanes=''.join(bars), simultaneous=f'{seconds:,.1f}', witness=witness,
                duration=elapsed((stop-START)/HZ), origin=START, stop=stop,
                samples=json.dumps(list(zip(at,ticks)),separators=(',',':')))


def signed(x):
    if abs(x)<.005:
        return '0.00'
    return f'{x:+,.2f}'.replace('-', '−')


POLICIES=('baseline','adaptive')
DISPLAY=('clean','jit','baseline','adaptive')
LABELS=('적응형 · 정상','최적화 · 정상','적응형 · 장애','최적화 · 장애')


def pair(result):
    return [result[name] for name in POLICIES]


def rows(labels, result, category, metric):
    equipment = category=='resources'
    for name, label in labels.items():
        entries = [policy[category][name] for policy in pair(result)]
        old,new = [item[metric] for item in entries]
        if not all(math.isfinite(v) and v>=0 and (not equipment or v<=100.000001) for v in (old,new)):
            raise ValueError(f'invalid {category} {name}')
        if equipment:
            graphic = ''.join(f'<i style="width:{v:.4f}%"></i>' for v in [old,new])
            middle = f'<td aria-hidden="true" class="graph">{graphic}</td>'
        else:
            if len({item['count'] for item in entries})!=1:
                raise ValueError(f'unpaired wait denominator {name}')
            middle = f'<td>{entries[0]["count"]}</td>'
        cells=''.join(f'<td class="{policy}">{v:,.2f}</td>' for policy,v in zip(POLICIES,(old,new)))
        kind='' if equipment else ' class="less"' if new<old-.005 else ' class="more"' if new>old+.005 else ''
        yield (f'<tr data-id="{name}"><th scope="row">{label}</th>{middle}{cells}'
               f'<td{kind}>{signed(new-old)}</td></tr>')


def snapshots(result):
    measures = [
        ('총 생산 시간','분','duration_s',60),
        ('최종 분류량','개/시간','finished_per_h',1),
        ('양품 출하량','개/시간','accepted_per_h',1),
        ('용접 로봇 대기','초','weld_idle_s',1)
    ]
    for title, units, key, scale in measures:
        old,new=(k[key]/scale for k in pair(result))
        if not all(math.isfinite(v) and v>=0 for v in (old,new)):
            raise ValueError('invalid measure '+key)
        diff=new-old
        favorable = diff>0 if units=='개/시간' else diff<0
        color = 'soft' if abs(diff)<.005 else 'less' if favorable else 'more'
        yield (f'<div data-kpi="{key}"><dt>{title}</dt>'
               f'<dd><strong>{new:,.2f}</strong> <small>{units}</small>'
               f'<em class="{color}">{signed(diff)}</em></dd>'
               f'<dd class="bases">기존 적응형 <b>{old:,.2f}</b></dd></div>')


def links(root):
    for name, title in [
        ('README.md','실행 안내'),('analysis/comparison.md','비교 보고서'),('verification/summary.json','검증 요약'),
        ('media/FDW_Buffer.mp4','전경 영상 MP4'), ('media/shots.csv','화면별 시각'),
        ('analysis/comparison.svg','비교 그래프'),
        ('analysis/resources.csv','설비별 시간'), ('analysis/waits.csv','공정별 대기'),
        ('analysis/parts.csv','판재별 내역'), ('analysis/attempts.csv','시도별 내역'),
        ('analysis/scenarios.csv','시나리오'), ('analysis/matrix.csv','조건별 성과'),
        ('analysis/exact.csv','고정 조건 비교'),('analysis/weld.csv','용접 로봇 내역'),('analysis/trials.csv','시드별 결과'),('input/design.json','시험 설정'), ('analysis/faults.csv','장애별 복구 기록'),('analysis/metrics.json','전체 집계'),
        ('verification/scans.csv','실행별 검사값'),
    ]:
        if (root/name).is_file():
            download=' download' if name.endswith('.csv') else ''
            yield f'<a href="{name}"{download}>{title}</a>'


def storage(root):
    for name,label in [('raw','Isaac Sim 원본과 이벤트'),('analysis','비교표와 계산 결과'),('media','영상과 장면표'),
                       ('verification','검증 기록'),('input','입력과 시드'),('experiments','실행 코드')]:
        if (root/name).is_dir():
            yield f'<a href="{name}/"><b>{name}/</b>{label}</a>'


def buffer_rows(result):
    def summary(run):
        n=run['completed']
        parts=run['parts']
        fork=run['fork_wait_s']
        share=run['avg_fork_occupancy']
        if (len(parts)!=n or any(p['fork_hold_s']<0 for p in parts) or
            not math.isclose(fork,sum(p['fork_hold_s'] for p in parts),abs_tol=.00001) or
            not math.isclose(share,fork*100/run['duration_s'],abs_tol=.00001) or
            not math.isclose(run['mean_wip'],sum(p['after_start_s'] for p in parts)/run['duration_s'],abs_tol=.00001)):
            raise ValueError('invalid supply and inventory accounting')
        return (run['weld_ledger']['arrival_wait_s']['repair'],fork/n,max(p['fork_hold_s'] for p in parts),
                share,run['mean_wip'],run['peak_wip'],run['mean_in_process_queue_s'],run['mean_total_queue_s'])
    labels=['회송품 도착 대기 (초)','포크 대기 평균 (초)','포크 대기 최대 (초)','포크 대기 점유율 (%)',
            '평균 재공품 (개)','최대 재공품 (개)','투입 후 대기 (초/장)','투입 전후 대기 (초/장)']
    for i,(label,old,new) in enumerate(zip(labels,*map(summary,pair(result)))):
        if not all(math.isfinite(v) and v>=0 for v in (old,new)):
            raise ValueError('invalid buffer KPI '+label)
        shade='less' if new<old-.005 else 'more' if new>old+.005 else 'soft'
        suffix='%p' if i==3 else ''
        yield (f'<tr><th scope="row">{label}</th><td class="baseline">{old:,.2f}</td>'
               f'<td class="adaptive">{new:,.2f}</td><td class="{shade}">{signed(new-old)}{suffix}</td></tr>')


def fork_chart(result):
    before,after=({p['part_id']:p['fork_hold_s'] for p in r['parts']} for r in pair(result))
    if not before.keys()==after.keys() or len(after)!=result['adaptive']['completed']:
        raise ValueError('supply chart does not have matching part IDs')
    longest=max(1,*before.values(),*after.values())
    for part in sorted(after):
        old,new=before[part],after[part]
        yield (f'<div data-part="{escape(part)}"><span>{escape(part[-2:])}번</span>'
               f'<div class="graph"><i style="width:{100*old/longest:.3f}%"></i>'
               f'<i style="width:{100*new/longest:.3f}%"></i></div>'
               f'<b>{old:.1f}</b><b>{new:.1f}</b></div>')


def concurrent(result):
    for key,label in zip(DISPLAY,LABELS):
        m=result[key]
        v=m['overlap_seconds']
        active=v['form_arc_scan']
        if not 0<=active<=.0000001+min(v[name] for name in ('form_arc','form_scan','arc_scan')):
            raise ValueError('inconsistent overlap duration')
        yield (f'<tr data-run="{key}"><th scope="row">{label}</th>'
               f'<td>{m["duration_s"]:,.1f}</td><td>{m["weld_idle_s"]:,.1f}</td>'
               f'<td>{v["form_arc"]:,.1f}</td><td>{v["form_scan"]:,.1f}</td>'
               f'<td>{v["arc_scan"]:,.1f}</td><td>{active:,.1f}</td></tr>')


def delays(result):
    def values(policy):
        flow=policy['weld_ledger']
        waits=flow['arrival_wait_s']
        series=[waits['fresh'],waits['repair'],flow['on_jig_wait_s']]
        if not math.isclose(sum(series),policy['weld_idle_s'],abs_tol=1e-5):
            raise ValueError('welding wait denominator mismatch')
        return series
    for key,old,new in zip(('신규 원통 도착','재용접품 도착','지그 위 파지 대기'),*map(values,pair(result))):
        shade='less' if new<old else 'more' if new>old else 'soft'
        yield (f'<div><span>{key}</span> <b>{old:.2f} → {new:.2f}초</b>'
               f'<strong class="{shade}">{signed(new-old)}초</strong></div>')


def fault_info(timed,revised,indices):
    records=sorted(timed['faults'],key=lambda e:e['begin'])
    if len(records)!=len(FAULTS) or {e['kind'] for e in records}!=set(FAULTS):
        raise ValueError('missing incident')
    for e in records:
        i=indices[e["begin"]]
        kind=e['kind']
        sec=(e['end']-e['begin'])/HZ
        delay=(e['after']-e['before'])/HZ
        part=e['part_id'][-2:]+'번'
        rev=revised[kind]
        estimate=(rev['old_end']-e['begin'])/HZ
        if rev['end']!=e['end'] or not e['begin']+12*HZ==rev['tick']<e['end']:
            raise ValueError('maintenance clock mismatch')
        span=elapsed((e['begin']-START)/HZ)+' – '+elapsed((e['end']-START)/HZ)
        if kind=='battery':
            src,dst=e['from_carrier'],e['to_carrier']
            desc='공급'
            move=f'{part} 공급을 {src}에서 {dst}로 변경' if src!=dst else f'{part} 공급에 {src} 배정 유지'
        elif kind=='robot':
            desc='파지'
            move=f'{part} 지그 대기 후 파지 재개'
        else:
            desc='성형'
            move=f'{part} 판재 성형 시점 재계산'
        yield (f'<button data-replay="{i}" title="해당 장애 장면 재생"><b>{FAULTS[kind]}</b>'
               f'<span>예상 정지 {estimate:g} → {sec:g}초</span><p>{move}</p>'
               f'<p>직전 계획 대비 {desc} 시작 {signed(delay)}초</p>'
               f'<small>공정 {span}<i aria-hidden="true">▶</i></small></button>')


def matrix(result):
    trials=result['matrix']
    rates=sorted({q['p'] for q in trials})
    factors=sorted({q['scale'] for q in trials})
    table={(q['p'],q['scale']):q for q in trials}
    if len(table)!=len(trials) or len(table)!=len(rates)*len(factors) or not rates or not factors:
        raise ValueError('expected distinct test cells for every rate and duration')
    gains=max(.01,max(abs(q['gain_pct']) for q in trials))
    heading=''.join(f'<th scope="col">{s:g}×</th>' for s in factors)
    body=[]
    for p in rates:
        body.append(f'<tr><th scope="row">{p:.0%}</th>')
        for scale in factors:
            q=table[p,scale]
            values=[q[k] for k in ('baseline_s','adaptive_s','gain_pct','delta_s','ci_low_s','ci_high_s','events','overlap_s')]
            t0,t1,gain,delta,low,high,count,parallel=values
            if (not all(math.isfinite(v) for v in values) or not 0<=p<=1 or scale<=0 or q['n']!=30
                or min(t0,t1)<=0 or not 0<=parallel<=t1 or not 0<=count<=3 or high<low
                or abs(t1-t0-delta)>.02 or abs(gain-100*(t0/t1-1))>.01):
                raise ValueError(f'invalid paired cell {p} {scale}')
            color='102,234,208' if gain>=0 else '255,146,112'
            active=p==max(rates) and scale==(1 if 1 in factors else factors[-1])
            body.append(f'<td><button data-p="{p}" data-scale="{scale}" aria-pressed="{str(active).lower()}" '
                        f'aria-label="발생 확률 {p:.0%}, 복구 시간 {scale:g}배, 분류량 증감 {signed(gain)}%" '
                        f'style="--tint:rgba({color},{.06+.22*abs(gain)/gains:.3f})">{signed(gain)}%</button></td>')
        body.append('</tr>')
    numeric=[{key:float(value) for key,value in q.items()} for q in trials]
    return dict(matrix_head=heading, matrix_body=''.join(body), cell_count=len(trials),
                trial_data=json.dumps(numeric,separators=(',',':'),allow_nan=False))


def build(root):
    result=load(root/'analysis/metrics.json')
    marks=load(root/'media/chapters.json')
    for ext in ('mp4','webm'):
        if not (root/'media'/('FDW_Buffer.'+ext)).stat().st_size:
            raise ValueError('missing movie')
    before,after=pair(result)
    if len({tuple(r[k] for k in ('completed','passed','failed','reworks','inspections')) for r in pair(result)})!=1:
        raise ValueError('different lots or outcomes')
    if after['passed']+after['failed']!=after['completed'] or after['inspections']!=after['completed']+after['reworks']:
        raise ValueError('invalid lot')
    for record in pair(result):
        for count,qty in [('completed','finished_per_h'),('passed','accepted_per_h')]:
            if not math.isclose(record[count]*3600/record['duration_s'],record[qty],rel_tol=.00001):
                raise ValueError('inconsistent throughput denominator')
    capture=activity(root,marks,after)
    if abs(float(capture['simultaneous'].replace(',',''))-after['overlap_seconds']['form_arc_scan'])>.050001:
        raise ValueError('timeline and simulation overlap KPI disagree')
    gain=100*(after['finished_per_h']/before['finished_per_h']-1)
    welder=after['resources']['weld_robot']
    prior=before['resources']['weld_robot']
    drill=[]
    for family, labels, suffix in (('설비 가동률 (%)',EQUIPMENT,'pct'),('공정별 평균 대기 (초)',STAGES,'s')):
        entries=''.join(f'<tr data-field="{key}_{suffix}"><th scope="row">{title}</th><td></td><td></td><td></td></tr>'
                        for key,title in labels.items())
        drill.append(f'<article><h4>{family}</h4><table><thead><tr><th>항목</th><th>적응형</th><th>최적화</th><th>증감</th></tr></thead><tbody>{entries}</tbody></table></article>')
    checks=result['checks']
    if checks['failures'] or checks['pairs']!=sum(c['n'] for c in result['matrix']) or checks['unique_seeds']!=30:
        raise ValueError('matrix contains unfinished pairs or invalid denominators')
    return HTML.substitute(
        delays="".join(delays(result)), drill=''.join(drill), paired=checks['pairs'],
        **capture, **matrix(result), buffers="".join(buffer_rows(result)), forks="".join(fork_chart(result)), n=after['completed'], nc=len(marks), cases=''.join(fault_jumps(marks,after)),
        chapters='\n'.join(chapters(marks,after['duration_s'])), refs='\n'.join(links(root)), locations=''.join(storage(root)),
        simultaneous_rows=''.join(concurrent(result)),
        busy=f"{prior['busy_s']:,.1f} → {welder['busy_s']:,.1f}",
        utilization=signed(welder['utilization_pct']-prior['utilization_pct']),
        passed=after['passed'],failed=after['failed'],reworks=after['reworks'],attempts=after['inspections'],
        metrics='\n'.join(snapshots(result)), equipment='\n'.join(rows(EQUIPMENT,result,'resources','utilization_pct')),
        waits='\n'.join(rows(STAGES,result,'waits','mean_s')),gain=signed(gain))


HTML = Template(r'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self' file:; img-src data:;">
<title>재용접 회송·공급 버퍼 최적화 · FDW-OPS</title>
<style>
:root{color-scheme:dark;--ink:#f3f8fa;--muted:#acc0cb;--bg:#07141e;--panel:#102635;--line:#264250;--green:#66ead0;--blue:#a3bfdf;--amber:#ffc875;--mono:Consolas,Menlo,monospace}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.55 "Segoe UI","Malgun Gothic","Apple SD Gothic Neo",sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
h1,h2,h3,p,dd,dt,dl{margin:0}
button,input,select{font:inherit;color:inherit;cursor:pointer;padding:0;border:0;margin:0;background:none}
button,select,a{border-radius:7px;transition:color .15s,background-color .15s}
a{color:var(--green);text-underline-offset:4px}
button:hover,select:hover,a:hover{color:var(--green);background:#1b3948}
button:focus-visible,input:focus-visible,a:focus-visible,select:focus-visible{outline:2px solid var(--green);outline-offset:-2px}
svg{width:22px;height:22px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex-shrink:0}
[hidden]{display:none!important}
main{--side:clamp(282px,21vw,362px);--gap:clamp(14px,1.4vw,28px);--head:76px;width:calc(100% - 3.7vw);max-width:clamp(1015px,calc((100dvh - var(--head) - 154px)*16/9 + var(--side) + var(--gap)),2440px);margin:auto}
header,.brand,.corner,.action,.strip,.controls,.transport,.heading,.legend,.refs,footer{display:flex;align-items:center}
header,.strip,.heading,footer{justify-content:space-between}
header{height:var(--head)}
.brand{gap:18px}
.logo{display:flex;align-items:center;gap:10px;color:var(--green);font:bold 21px/1 "Segoe UI",sans-serif;letter-spacing:.03em;white-space:nowrap}
.logo svg{width:34px;height:34px;stroke-width:1.35}
h1{font-size:clamp(18px,1.35vw,25px);letter-spacing:-.05em;padding-left:18px;border-left:1px solid #395862}
.corner{gap:16px}
.corner>span{font-size:14px;color:var(--muted)}
.action{justify-content:center;gap:7px;text-decoration:none;padding:8px 14px;font-size:14px;font-weight:600;white-space:nowrap;border:1px solid #32625f;background:#0b2d32}
.action:hover{background:#154341}
.action svg{height:18px;width:18px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) var(--side);gap:var(--gap)}
#player,aside,.block{min-width:0;overflow:hidden;border:1px solid var(--line);border-radius:14px;background:var(--panel)}
#player{position:relative;display:flex;flex-direction:column}
#screen{position:relative;aspect-ratio:16/9;background:#06131a;overflow:hidden}
video{display:block;width:100%;height:100%;position:absolute;inset:0;object-fit:contain}
#tap{position:absolute;inset:0;width:100%;height:100%;background:none;display:grid;place-items:center}
#tap svg{padding:17px;width:66px;height:66px;color:var(--green);fill:var(--green);stroke-width:1;display:block;border:1px solid #4ed7bf;border-radius:50%;background:#04212cd9}
#tap:hover svg{background:#113c45}
#notice{position:absolute;inset:0;display:grid;place-content:center;justify-items:center;text-align:center;gap:16px;background:#091b26ed;padding:22px}
.playing #tap svg,.playing .start,#player:not(.playing) .stop{display:none}
.transport button,.tools button{display:flex;gap:7px;justify-content:center;align-items:center;min-width:37px;height:38px;padding:0 6px}
#play{color:var(--green)}
#play svg{fill:currentColor;stroke-width:1.3}
#toolbar{border-top:1px solid var(--line);padding:4px 15px 8px}
#seek{width:100%;height:20px;display:block;appearance:none;--pct:0%;accent-color:var(--green);background:transparent}
#seek::-webkit-slider-runnable-track{height:4px;border-radius:3px;background:linear-gradient(to right,var(--green) 0 var(--pct),#3b5a6b var(--pct) 100%)}
#seek::-webkit-slider-thumb{appearance:none;width:13px;height:13px;border-radius:50%;margin-top:-4.5px;background:var(--green)}
#seek::-moz-range-track{height:4px;background:#3b5a6b}
#seek::-moz-range-thumb,#seek::-moz-range-progress{background:var(--green);border:0}
.controls{gap:12px}
.transport,.controls time,.tools{flex-shrink:0}
time{font:14px/1.5 var(--mono);white-space:nowrap}
#duration,.soft{color:var(--muted)}
#now{font-size:14px;color:var(--green);text-overflow:ellipsis;overflow:hidden;white-space:nowrap;padding-left:5px}
.tools{margin-left:auto;display:flex;gap:5px;align-items:center}
#speed{padding:6px;font:600 14px/1.3 "Segoe UI",sans-serif;background:var(--panel)}
#full{font-size:14px}
#player:fullscreen{border:0;border-radius:0;background:#000}
#player:fullscreen #screen{height:100%;width:100%}
#player:fullscreen #toolbar{position:absolute;inset:auto 0 0;background:#071722ed;transition:opacity .25s}
#player:fullscreen.quiet #toolbar{opacity:0;pointer-events:none}
#player:fullscreen.quiet #tap{cursor:none}
aside{display:grid;grid-template-rows:auto minmax(0,1fr)}
.strip{border-bottom:1px solid var(--line);padding:15px 18px;gap:6px}
.strip h2{font-size:16px;letter-spacing:-.025em}
.strip span{font:14px/1 var(--mono);color:var(--muted)}
nav{height:0;min-height:100%;padding:8px;overflow:auto;scrollbar-width:thin;scrollbar-color:#3a5a67 transparent}
nav button{display:grid;align-items:center;text-align:left;grid-template-columns:24px auto 44px;gap:7px;width:100%;padding:13px 10px;font-size:clamp(14px,1vw,17px);line-height:1.45;border-radius:8px}
nav button+button{margin-top:3px}
nav b{font:14px var(--mono);color:var(--muted)}
nav time{justify-self:end;font-size:13px;color:var(--muted)}
nav button[aria-current]{background:#143e42;box-shadow:inset 3px 0 var(--green);font-weight:600}
nav button[aria-current],nav button[aria-current] :is(time,b){color:var(--green)}
.strip .soft{font-size:12px}
.help{display:flex;justify-content:space-between;align-items:center;gap:12px;font-size:13px;color:var(--muted);margin:14px 0 0}
kbd{font:13px var(--mono);color:#dcebf1;background:#112633;border:1px solid #315160;padding:2px 6px;border-radius:4px}
.help span{display:flex;align-items:center;gap:6px;white-space:nowrap}
.help kbd:not(:first-child){margin-left:8px}

#compare{margin-top:30px;padding-top:25px;border-top:1px solid var(--line);scroll-margin-top:10px}
.heading{gap:14px;flex-wrap:wrap}
.heading h2{font-size:clamp(22px,1.8vw,34px);letter-spacing:-.05em}
h2 strong,dd strong{color:var(--green)}
.legend{gap:15px;color:var(--muted);font-size:14px;flex-wrap:wrap}
.legend span::before{content:"";display:inline-block;height:9px;width:9px;margin-right:7px;border-radius:3px;background:var(--blue)}
.legend span:nth-child(2)::before{background:var(--amber)}
.legend span:nth-child(3)::before{background:var(--green)}
.meta{margin:10px 0 18px;color:var(--muted);font-size:14px}
dl,.blocks,.notes{display:grid;gap:var(--gap)}
dl{grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;background:#0b202e;border:1px solid var(--line);border-radius:14px;padding:17px 5px 20px;margin-bottom:var(--gap)}
dl>div{padding:0 clamp(10px,1vw,22px);min-width:0}
dl>div+div{border-left:1px solid var(--line)}
dt{font-size:14px;font-weight:600}
dd{display:flex;gap:6px;align-items:baseline;white-space:nowrap;margin-top:3px}
dd strong{font-size:clamp(25px,2.1vw,37px);font-weight:600}
dd small{font-size:14px;color:var(--muted)}
dd em{font-style:normal;font-size:clamp(13px,1.1vw,17px);font-weight:600;margin-left:5px}
.bases{font-size:clamp(12px,.91vw,15px);gap:5px;color:var(--muted)}
.bases b{font-weight:600;color:var(--blue)}
.bases b:last-child{color:var(--amber)}
.bases i{width:1px;height:10px;background:#446473;margin:0 4px}
.blocks,.notes{grid-template-columns:repeat(2,minmax(0,1fr))}
.block{padding:16px 18px}
h3{font-size:18px;letter-spacing:-.03em}
h3 small{color:var(--muted);font-size:13px;font-weight:400}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:clamp(13px,1.05vw,17px);margin-top:12px}
td,th{padding:8px 4px}
th{text-align:left;font-weight:500}
thead{color:var(--muted);font-size:.92em}
thead th:not(:first-child){text-align:right}
tr+tr,tbody{border-top:1px solid #25404e}


td.baseline{color:#fed195}
td:nth-child(2){color:var(--muted)}
td:last-child{font-weight:600}
.graph{width:18%;padding-right:14px}
.graph i{display:block;height:4px;background:var(--blue);border-radius:2px}
.graph i+i{background:var(--amber);margin-top:3px}
.graph i+i+i{background:var(--green)}
.less{color:var(--green)}
.more{color:#ffad91}
.block p,.notes p,footer{font-size:14px;line-height:1.7;color:var(--muted)}
.block p{margin-top:12px}
.notes{padding:22px 0}
.notes p{margin-top:9px}
.notes h3{font-size:16px}
.notes b{font-weight:600;color:var(--ink)}
footer{border-top:1px solid var(--line);padding:20px 0 40px;gap:15px;flex-wrap:wrap}
.refs{gap:16px;flex-wrap:wrap}
.cases{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));align-items:center;gap:var(--gap);margin-top:16px}
.cases button{display:flex;align-items:center;gap:10px;padding:10px 15px;border:1px solid var(--line);border-radius:10px;background:#0c202c;font-weight:600;font-size:15px}
.cases button:hover,.cases button[aria-current]{background:#183241;border-color:#c49a62}
.cases button svg{width:23px;height:23px;color:var(--amber);fill:var(--amber);stroke-width:1}
.cases time{margin-left:auto;color:var(--muted)}
nav button.alert:not([aria-current]) b{color:var(--amber)}
nav button{overflow-wrap:anywhere}
#toolbar{background:var(--panel)}
.detail-line{margin:0;padding:14px 0 0;color:var(--muted)}
#paired{margin-top:var(--gap);padding:18px 20px}
#paired small{display:inline-block;margin-left:6px}
#paired th{white-space:normal}
#paired p span{display:block}
#paired th:nth-child(1){width:25%}
@media(max-height:770px) and (min-width:961px){main{--head:60px}#toolbar{padding:2px 10px 4px}.help{margin-top:10px}nav button{padding:9px 8px}.cases button{padding:7px 13px}.cases{margin-top:12px}}
@media(max-width:1220px){.block{padding:15px 13px}.graph{width:14%;padding-right:7px}th,td{padding:8px 3px}.bases i{display:none}.bases{gap:4px}.bases b:nth-child(1){margin-right:6px}}
@media(max-width:1120px){.help{font-size:12px}.help kbd:not(:first-child){margin-left:3px}.controls{gap:7px}#full span{display:none}.graph{width:11%}.block{padding:14px 12px}dl{gap:4px}.bases{font-size:11px}}
@media(max-width:960px){
main{--head:65px;width:95%}.corner>span,.help span{display:none}.layout,.blocks,.notes{grid-template-columns:1fr}
aside{display:flex;flex-direction:column}.strip{padding:10px 14px}nav{height:auto;min-height:0;max-height:225px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));align-items:stretch}
nav button{padding:9px}nav button+button{margin-top:0}#compare{margin-top:22px}dl{grid-template-columns:repeat(2,minmax(0,1fr));gap:16px 0}dl>div:nth-child(3){border-left:0}
.graph{width:23%}table{font-size:15px}.bases{font-size:12px}.cases button{padding:10px;gap:6px}.cases{gap:9px}
}
@media(max-width:660px){
main{--head:60px}.brand,.logo{gap:7px}.logo{font-size:16px}.logo svg{width:26px;height:26px}.action{padding:6px 9px;font-size:13px}.action svg,#now{display:none}
h1{font-size:15px;padding-left:8px}.controls{gap:5px}#toolbar{padding:1px 8px 5px}.transport button,.tools button{min-width:32px}
nav{grid-template-columns:1fr;max-height:230px}#tap svg{padding:12px;height:50px;width:50px}body{font-size:14px}
dd{gap:3px}dd strong{font-size:22px}dd small{font-size:11px}dt{font-size:13px}dd em{margin-left:auto;font-size:12px}dl>div{padding:0 8px}
table{font-size:13px}td,th{padding:8px 2px}.block,#paired{padding:12px}.heading{gap:9px}thead th{white-space:normal;line-height:1.3}
thead th:first-child{white-space:nowrap}.cases button{display:grid;grid-template-columns:auto auto;gap:1px 5px;justify-content:center;font-size:13px;padding:8px}.cases button svg{width:17px;height:17px}.cases time{grid-column:2;justify-self:start;margin:0;font-size:12px}.bases{display:grid;grid-template-columns:auto auto;justify-content:start;font-size:12px;gap:1px 6px}
.graph,.graph-head{display:none}.cases{gap:5px}.legend{gap:12px;font-size:13px}.meta{font-size:13px}#paired th:nth-child(1){width:18%}
}
@media(max-width:440px){.logo svg{display:none}.controls time{font-size:12px}#speed{padding:4px}nav button{padding:8px}.cases button{padding:6px 3px}.cases button svg{display:none}.cases time,.cases span{grid-column:1}.cases time{justify-self:center}#paired abbr{display:none}.block,#paired{padding:12px 8px}dd em{font-size:11px}h1{font-size:14px}}
@media(max-width:390px){dd strong{font-size:19px}td,th{font-size:12px}.logo{display:none}h1{border:0;padding-left:0}.transport .jump{display:none}.block{padding:10px}table{font-size:12px}.cases button{font-size:12px}dl{padding:12px 1px}dl>div{padding:0 5px}}
@media(max-width:348px){dd{flex-wrap:wrap}dd em{width:100%}td,th{font-size:11px}dd strong{font-size:16px}td,th{padding:7px 1px}}
.fault-info{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:var(--gap);margin-top:var(--gap)}
.fault-info>div{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:#0c202c}
.fault-info span{display:inline-block;margin-left:12px;font-size:13px;color:var(--amber)}
.fault-info p{font-size:14px;color:var(--muted);margin-top:5px}
.fault-info p+p{font-size:13px;color:var(--blue);margin-top:3px}
#paired tbody tr:last-child{background:#102f39}
#paired tbody tr:last-child>*{font-weight:600}
@media(max-width:960px){.fault-info>div{padding:12px}.fault-info span{display:block;margin:4px 0}.fault-info{gap:8px}}
@media(max-width:660px){.fault-info{grid-template-columns:1fr}.fault-info span{display:inline-block;margin:0 0 0 7px}#paired td:nth-child(n+6),#paired th:nth-child(n+6),#paired p span{display:none}}

#timeline{margin-top:var(--gap);padding:16px 20px 14px}
.track-heading{display:flex;align-items:center;gap:12px 25px;flex-wrap:wrap}
.track-heading h2{font-size:18px}
.active-readout,.overlap{font-size:14px;color:var(--muted)}
.track-heading b{color:var(--green);font-family:var(--mono)}
.overlap b{font-family:inherit}
.track-heading button{margin-left:auto;padding:6px 12px;font-size:13px}
.lanes{display:grid;grid-template-columns:80px minmax(0,1fr);grid-template-rows:repeat(6,24px);align-items:center;position:relative;margin:14px 4px 0 0}
.track-name{font-size:13px;color:var(--muted)}
.lane{position:relative;min-width:0;height:14px;background:repeating-linear-gradient(to right,#2b4855 0 1px,#0a1b27 1px 10%)}
.lane button,.lane i{height:100%;min-width:2px;position:absolute;top:0;display:block;background:#65aee4;border-radius:2px;opacity:.88}
.lane[data-kind="buffer"] button,.lane[data-kind="buffer"] i{background:#83d6fd}
.lane[data-kind="buffer"] i{opacity:.48}
.lane[data-kind="repair"] button{background:#ff95ae}
.lane[data-kind="arc"] button{background:var(--green)}
.lane[data-kind="scan"] button{background:#bcacee}
.lane[data-kind="fault"] button{background:var(--amber)}
.lane button.hot,.lane button:hover,.lane button:focus-visible{opacity:1;outline:1px solid white;outline-offset:2px;z-index:2}
.playfield{inset:0 0 0 80px;pointer-events:none;position:absolute;z-index:3}
#needle{width:2px;position:absolute;top:0;bottom:0;background:#fff;box-shadow:0 0 4px #07141e}
#needle::before{position:absolute;top:-4px;left:-4px;content:"";border:5px solid transparent;border-top:7px solid white}
.timeline-tip{display:flex;align-items:center;justify-content:space-between;gap:3px 12px;flex-wrap:wrap;margin:8px 0 0}#activeSteps{color:var(--green);font-size:14px;font-weight:600;white-space:pre-wrap}#timeline p{margin-top:0;font-size:13px}
@media(max-width:740px){.track-heading{gap:6px 12px}#timeline{padding:14px 12px}.track-heading h2{font-size:16px}.track-heading button{margin-left:0}.active-readout,.overlap{font-size:13px}.lanes{grid-template-columns:66px minmax(0,1fr)}.playfield{left:66px}.track-name{font-size:12px}}

.legend span::before,.bases b,.bases b:last-child{color:var(--amber)}
.legend span::before{background:var(--amber)}
.legend span:nth-child(2)::before,.graph i+i{background:var(--green)}
.graph i{background:var(--amber)}
td.adaptive{color:var(--green);font-weight:600}
.bases{display:flex;align-items:center}
#equipment tbody tr[data-id="weld_robot"]{background:#163440}
#concurrent{margin-top:var(--gap)}
#concurrent td:last-child{color:var(--green)}
#concurrent tbody tr:nth-child(odd){background:#0d222e}
#concurrent th{white-space:normal}
#concurrent th:first-child{white-space:nowrap}
#paired .heading small{color:var(--muted)}
.scenario-grid{display:grid;grid-template-columns:1.2fr 1fr;gap:var(--gap);align-items:start;margin-top:12px}
#scenarios{margin:0}
#scenarios tbody tr:last-child{background:none}
#scenarios tbody td,#scenarios th{padding:4px}
#scenarios tbody td{width:25%}
#scenarios thead th:not(:first-child){text-align:center}
#scenarios tbody tr{border:none}
#scenarios button{color:var(--ink);width:100%;padding:8px 3px;background:var(--tint);font-variant-numeric:tabular-nums}
#scenarios button:hover,#scenarios button[aria-pressed=true]{outline:2px solid var(--green);outline-offset:-2px;background:#143e42;color:var(--green);font-weight:600}
.detail{background:#0a1d29;display:grid;grid-template-columns:1fr auto;gap:10px 14px;color:var(--muted);padding:17px;font-size:14px;border-radius:10px;border:1px solid var(--line)}
.detail h4,.detail>span{margin:0 0 2px;font-size:16px;color:var(--ink)}
.detail>span{justify-self:end;color:var(--green);font-weight:600}
.detail>div{display:flex;flex-wrap:wrap;justify-content:space-between;grid-column:span 2;gap:0 8px}
.detail b{color:var(--ink);font-weight:600}
.detail #bounds{color:var(--blue)}
.fault-info button{display:block;text-align:left;background:#0b202e;border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.fault-info button:hover{background:#163440;border-color:var(--amber)}
.fault-info small{display:flex;justify-content:space-between;color:var(--muted);margin-top:8px;font-size:13px}
.fault-info i{font-size:11px;color:var(--amber);font-style:normal}
.fault-info span{margin-left:6px}
@media(max-width:960px){.scenario-grid{grid-template-columns:1fr}.detail{padding:14px}.fault-info button{padding:10px 12px}.fault-info span{margin-left:0}}
@media(max-width:660px){#concurrent td,#concurrent th{font-size:12px;padding:8px 2px}#concurrent th:first-child{white-space:normal}#concurrent th{max-width:52px}#concurrent tr>*:nth-child(4),#concurrent tr>*:nth-child(5){display:none}.fault-info span{margin-left:7px}#scenarios tbody td,#scenarios th{padding:2px}.detail h4,.detail>span{font-size:14px}.detail{font-size:13px}.bases{font-size:12px}}

.drill{padding:12px 15px;border-radius:9px;background:#102f3c;margin-top:13px}
.drill summary{color:var(--green);cursor:pointer;font-size:14px;font-weight:600}
.drill summary span{color:var(--ink);margin-left:8px}
.drill h4{font-size:15px;margin:16px 0 0}
.drill tr td:nth-child(2){color:var(--amber)}
.drill tr td:nth-child(3){color:var(--green)}
@media(max-width:510px){.drill{padding:10px}.drill summary span{display:block;margin:2px 0}}

#delays{margin-top:16px;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px 14px}
#delays div{border-left:3px solid #46737e;padding:0 12px}
#delays span{display:block;color:var(--muted);font-size:13px}
#delays b{font-size:16px;font-weight:600}#delays strong{font-size:14px;margin-left:14px}
@media(max-width:940px){#delays strong{margin:0;display:block}}
@media(max-width:660px){#delays{grid-template-columns:1fr}#delays div{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 8px;padding:0 0 0 8px}#delays b{font-size:13px}#delays strong{font-size:12px}}

#buffer{margin-bottom:var(--gap)}
#buffer th{white-space:normal}
#buffer tr:first-child td,#buffer tr:nth-child(5) td{background:#163440}
#forks{display:grid;gap:6px;margin:16px 0 8px}
#forks>div{display:grid;grid-template-columns:3em minmax(0,1fr) 4em 4em;gap:6px;align-items:center;font-size:14px}
#forks .graph{display:block;width:auto;padding-right:0}
#forks b{text-align:right;font-weight:500;color:var(--amber)}
#forks b:last-child{color:var(--green)}
#forks>div:first-child,#forks>div:first-child b{color:var(--muted)}
.trips{display:flex;gap:6px 12px;flex-wrap:wrap;padding:12px 0 4px}
.trips button{color:#ffc7d3;border-color:#794b62;background:#2c2534;font-size:13px;padding:5px 10px}
.trips button:hover{background:#513046}
#files{width:100%;min-width:0}
#files p{color:var(--muted);margin:5px 0 12px}
#files code{font-size:14px;overflow-wrap:anywhere;color:var(--ink)}
.locations{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-bottom:20px}
.locations a{display:block;border:1px solid var(--line);padding:10px 14px;font-size:14px;color:var(--muted);text-decoration:none}
.locations b{color:var(--green);display:block;font:600 16px/1.5 var(--mono)}
.corner>a:first-of-type{font-size:14px;text-decoration:none;white-space:nowrap}
@media(max-width:760px){.locations{grid-template-columns:1fr 1fr}.corner>a:first-of-type{display:none}}
@media(max-width:510px){.locations{gap:6px}.locations a{font-size:12px;padding:8px}.locations b{font-size:14px}
#forks>div{font-size:13px}.trips{gap:6px}.trips button{padding:5px 7px;font-size:12px}}
</style>
</head>
<body>
<main>
<header id="top">
<div class="brand">
<div class="logo"><svg viewBox="0 0 28 28" aria-hidden="true"><path d="M3 6.5 14 1l11 5.5V21l-11 6L3 21V6.5Zm0 0 11 6 11-6M14 13v14M8.5 4 20 10v9l-6 3.2-6-3.2v-5"/></svg>FDW-OPS</div>
<h1>재용접 회송·공급 버퍼 최적화</h1>
</div>
<div class="corner"><span>Isaac Sim  ·  초기 작업장 전경</span>
<a href="#files">저장 위치</a>
<a class="action" href="#compare">성과 비교<svg viewBox="0 0 24 24"><path d="M12 4v16m-7-7 7 7 7-7"/></svg></a></div>
</header>
<div class="layout">
<section id="player" aria-label="작업장 전체 화면 영상">
<div id="screen">
<video preload="auto" autoplay muted playsinline loop aria-label="판재 성형과 직선 용접, 검사, 재용접 회송과 장애 대응을 기록한 작업장 전경">
<source src="media/FDW_Buffer.webm" type='video/webm; codecs="vp9"'>
<source src="media/FDW_Buffer.mp4" type="video/mp4">
</video>
<button type="button" id="tap" aria-label="재생 또는 일시정지" tabindex="-1">
<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3 21 12 6 21Z"/></svg>
</button>
<div id="notice" role="alert" hidden><b>영상 파일을 열 수 없습니다.</b><span>압축을 풀고 media 폴더와 이 페이지를 함께 두세요.</span>
<a href="media/FDW_Buffer.webm">WebM 열기</a><a href="media/FDW_Buffer.mp4">MP4 열기</a></div>
</div>
<div id="toolbar">
<input type="range" id="seek" min="0" max="1" value="0" step="0.01" aria-label="재생 위치">
<div class="controls">
<div class="transport">
<button id="play" title="재생 또는 일시정지 (Space)" aria-label="재생">
<svg class="start" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3 21 12 6 21Z"/></svg>
<svg class="stop" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 4h4v16H5zm10 0h4v16h-4z"/></svg></button>
<button class="jump" id="back" aria-label="5초 뒤로" title="5초 뒤로 (←)"><svg viewBox="0 0 24 24"><path d="M3 4v6h6M3 10a9 9 0 1 1 1 7"/><text x="9" y="16" font-size="10" font-weight="bold" stroke="none" fill="currentColor">5</text></svg></button>
<button class="jump" id="ahead" aria-label="5초 앞으로" title="5초 앞으로 (→)"><svg viewBox="0 0 24 24"><path d="M21 4v6h-6m6 0a9 9 0 1 0-1 7"/><text x="9" y="16" font-size="10" font-weight="bold" stroke="none" fill="currentColor">5</text></svg></button>
</div>
<time><span id="elapsed">00:00</span> <span id="duration">/ --:--</span></time>
<span id="now"></span>
<div class="tools">
<select id="speed" aria-label="재생 속도" title="영상 재생 속도"><option value=".5">0.5×</option><option value="1" selected>1.0×</option><option value="1.5">1.5×</option><option value="2">2.0×</option></select>
<button id="full" title="전체 화면 전환 (F)" aria-label="전체 화면"><svg viewBox="0 0 24 24"><path d="M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6"/></svg><span>전체 화면</span></button>
</div>
</div>
</div>
</section>
<aside>
<div class="strip"><h2>주요 장면</h2><span id="index">– / $nc</span></div>
<nav aria-label="장면 선택">$chapters</nav>
</aside>
</div>
<div class="cases" role="group" aria-label="모의 장애 장면 바로 가기">$cases</div>
<div class="help">
<p>장면 목록은 영상 시간, 영상 속 시계는 공정 경과 시간입니다.</p>
<span><kbd>1–9</kbd>장면 이동 <kbd>Space</kbd>재생·정지 <kbd>← →</kbd>5초 이동 <kbd>F</kbd>전체 화면</span>
</div>
<section class="block" id="timeline" aria-label="공정별 동작 기록">
<div class="track-heading"><h2>공정별 가동 기록</h2>
<div class="active-readout">공정 경과 <b id="planttime">00:00</b> / $duration</div>
<span class="overlap">세 공정 동시 가동 <b>$simultaneous초</b></span>
$witness</div>
<div class="lanes">$lanes<div class="playfield"><i id="needle"></i></div></div>
<div class="trips" aria-label="재용접 회송 바로 가기">$trips</div>
<div class="timeline-tip"><span id="activeSteps"></span><p>공정 시간순으로 배치한 색 막대를 누르면 해당 동작을 볼 수 있습니다. 흐린 막대는 촬영 사이에 끝난 대기입니다.</p></div>
</section>
<section id="compare">
<div class="heading">
<h2>세 장애가 발생한 주문의 시간당 분류량 <strong>$gain%</strong></h2>
<div class="legend"><span>기존 적응형</span><span>최적화</span></div>
</div>
<p class="meta">두 방식에 판재 ${n}장의 같은 주문과 세 가지 장애를 적용했습니다. <b>최적화에서 기존 값을 뺀 차이</b>를 반올림해 표시합니다.</p>
<dl>$metrics</dl>
<div id="buffer" class="blocks">
<article class="block">
<h3>회송 대기와 재공품</h3>
<table aria-label="회송 및 공급 버퍼 지표"><thead><tr><th>지표</th><th>적응형</th><th>최적화</th><th>증감</th></tr></thead><tbody>$buffers</tbody></table>
<p>회송품 도착 대기는 용접 로봇이 재용접품을 기다린 시간의 합입니다. 평균 재공품은 성형 시작부터 최종 분류까지 각 원통이 공정에 머문 시간을 모두 더한 뒤 총 생산 시간으로 나눈 값입니다.</p>
</article>
<article class="block">
<h3>판재별 공급 포크 대기 <small> · 초</small></h3>
<div id="forks"><div><span>판재</span><span></span><b>적응형</b><b>최적화</b></div>$forks</div>
<p>성형 완료부터 공급 시작까지의 시간입니다. 평균에는 기다리지 않은 판재도 포함합니다. 포크 대기 점유율은 전체 생산 시간 중 이 대기가 차지한 비율입니다.</p>
</article>
</div>
<div class="blocks">
<article class="block">
<h3>설비 가동률 <small> · %</small></h3>
<table id="equipment" aria-label="설비별 가동률"><thead><tr><th>설비</th><th class="graph-head"></th><th>적응형</th><th>최적화</th><th>증감 (%p)</th></tr></thead><tbody>$equipment</tbody></table>
<p>첫 성형부터 마지막 분류까지 설비가 동작한 시간의 비율입니다. AMR은 빈차 주행을 포함하고, 정차와 인계 대기는 제외합니다.</p>
</article>
<article class="block">
<h3>공정별 평균 대기 <small> · 초/건</small></h3>
<table id="waits" aria-label="공정별 대기 시간과 증감"><thead><tr><th>공정</th><th>건수</th><th>적응형</th><th>최적화</th><th>증감 (초)</th></tr></thead><tbody>$waits</tbody></table>
<p>대기 0초인 작업도 포함했습니다. 재용접 회송 행에는 재작업 건당 공정 대기만 표시합니다. 이 값은 용접 로봇이 회송품을 기다린 시간과 구분합니다.</p>
</article>
</div>
<article class="block" id="concurrent">
<h3>용접 로봇 대기와 병렬 운전 <small> · 초</small></h3>
<table aria-label="정상과 장애 조건의 총 시간과 동시 가동 시간">
<thead><tr><th>운전 조건</th><th>총 생산</th><th>로봇 대기</th><th>성형과 아크</th><th>성형과 촬영</th><th>아크와 촬영</th><th>세 공정 동시</th></tr></thead>
<tbody>$simultaneous_rows</tbody></table>
<div id="delays">$delays</div>
<p>로봇 대기는 클램프 해제 뒤 파지 대기와 다음 원통을 기다리는 시간의 합입니다. 첫 투입 전과 마지막 작업 후는 제외합니다. 용접 로봇 작업 시간은 $busy초, 가동률 증감은 $utilization%p입니다.</p>
<p>동시 가동은 성형·용접 아크·검사 촬영 구간의 교집합입니다. 두 공정이 겹친 시간에는 세 공정이 겹친 시간도 포함됩니다.</p>
</article>
<div class="fault-info" aria-label="복구 시간의 초기 예측과 갱신">$faults</div>
<article id="paired" class="block">
<div class="heading"><h3>장애 발생 확률과 복구 시간에 따른 분류량 변화</h3>
<small>같은 조건에서 기존 적응형 대비 증감률</small></div>
<div class="scenario-grid">
<section>
<table id="scenarios" aria-label="장애 발생 확률별 복구 시간 배수와 시간당 분류량 변화율">
<thead><tr><th>발생 확률</th>$matrix_head</tr></thead>
<tbody>$matrix_body</tbody></table>
<p>각 장애의 발생 여부는 주문당 한 번씩 독립적으로 정했습니다. 기준 복구 시간은 배터리 부족 60초, 로봇 정지 30초, 성형기 고장 45초입니다. 열은 기준 시간에 곱한 배수입니다. 셀을 선택하면 상세 결과가 표시됩니다.</p>
</section>
<section class="detail" aria-live="polite">
<h4 id="condition"></h4><span id="effect"></span>
<div>평균 정지 건수 <b id="events"></b></div>
<div>적응형 생산 시간 <b id="old-time"></b></div>
<div>최적화 생산 시간 <b id="new-time"></b></div>
<div>생산 시간 차이 <b id="delta"></b></div>
<div>차이의 95% 신뢰구간 <b id="bounds"></b></div>
<div>용접 로봇 대기 <b id="idle-compare"></b></div>
<div>최적화 세 공정 동시 가동 <b id="triple"></b></div>
<div>평균 재공품 <b id="wip-compare"></b></div>
</section>
</div>
<details class="drill"><summary>선택한 조건의 설비 가동률과 공정별 대기 <span id="detail-condition"></span></summary>
<div class="blocks">$drill</div>
<p>가동률 차이는 %p, 대기시간 차이는 초 단위입니다. 적응형·최적화 열에는 해당 조건의 30회 평균을 표시합니다.</p>
</details>
<p>조건은 $cell_count개, 쌍대 비교는 총 $paired회입니다. 각 조건에 같은 난수 시드 30개를 반복 사용했습니다. 두 방식에 같은 장애와 복구 시간을 적용하고, 복구 시간에는 배수 적용 뒤 ±3% 범위의 균등 변동을 주었습니다. 분류량 증감은 평균 생산 시간의 비로 계산하고, 시간 차이의 95% 신뢰구간은 짝을 유지한 부트스트랩으로 구했습니다.</p>
</article>
<div class="notes">
<article>
<h3>비교 기준</h3>
<p>기존 적응형은 다음 판재를 미리 성형합니다. 최적화 방식은 재용접품 회송 일정과 공급 포크의 대기를 함께 고려해 성형과 이송 시점을 조정합니다. 두 방식에 같은 주문과 장애를 적용했습니다.</p>
</article>
<article>
<h3>검증 범위</h3>
<p>영상은 Isaac Sim에서 최적화 방식으로 운전한 기록입니다. 판재 $n장의 검사 $attempts회 중 재용접은 $reworks건이며, 최종 출하 $passed개와 격리 $failed개를 한 번씩 집계했습니다. 정책 비교와 확률별 분석은 이산사건 계산입니다. 장애 발생 확률은 모의 시험에 사용한 가정입니다.</p>
</article>
</div>
</section>
<footer>
<section id="files"><h3>데이터 저장 위치</h3><p>현재 화면이 저장된 폴더 <code id="location"></code></p>
<div class="locations">$locations</div>
<div class="refs">$refs</div></section>
<a class="action" href="#top">영상으로 돌아가기<svg viewBox="0 0 24 24"><path d="M12 20V4m-7 7 7-7 7 7"/></svg></a>
</footer>
</main>
<script>
'use strict';
const find = s => document.querySelector(s);
const localPath=decodeURIComponent(new URL('.',location.href).pathname);
find('#location').textContent=location.protocol==='file:'?localPath.replace(/^\/(?=[a-z]:)/i,''):new URL('.',location.href).href;
const video = find('video'), player = find('#player'), seek = find('#seek'), nav = find('nav');
const buttons = [...nav.querySelectorAll('button')], at = buttons.map(b=>Number(b.dataset.at));
const jumps=[...document.querySelectorAll('.cases button')];
jumps.forEach(b=>buttons[Number(b.dataset.jump)].classList.add('alert'));
const pad = n => String(n).padStart(2,'0');
const clock = t => pad(Math.floor(t/60))+':'+pad(Math.floor(t%60));
let selected=-1,hideId=0,pending=null;
video.muted=true;

const samples=$samples;
const t0=$origin,span=$stop-t0,needle=find('#needle'),planttime=find('#planttime');
const ranges=[...document.querySelectorAll('.lane button')];
function indexTick(t) {
  let left=0,right=samples.length;
  while(right-left>1){
    const i=(left+right)>>1;
    if(samples[i][0]<=t+.00001)left=i;else right=i;
  }
  return samples[left][1];
}
function paintTiming(t) {
  const tick=indexTick(t);
  needle.style.left=((tick-t0)/span*100)+'%';
  const secs=(tick-t0)/120;
  planttime.textContent=clock(secs%2===.5?Math.floor(secs):Math.round(secs));
  let described=[];
  for(const r of ranges){
    const a=Number(r.dataset.from),b=Number(r.dataset.to);
    const isFault=r.parentElement.dataset.kind==='fault';
    const active=isFault ? a<=tick && tick<b : (a<tick || tick===t0) && tick<=b;
    r.classList.toggle('hot',active);
    if(active)described.push(r.title.split(' · ')[0]);
  }
  find('#activeSteps').textContent=described.length?described.join('   ·   '):'그 외 작업';
}
document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>{
  jump(Number(b.dataset.go));resume();b.blur();
  if(!document.fullscreenElement)player.scrollIntoView({block:'start'});
});
const trials=$trial_data;
const cells=[...document.querySelectorAll('#scenarios button')];
const fmt=(v,places=2)=>v.toLocaleString('en-US',{minimumFractionDigits:places,maximumFractionDigits:places}).replace('-','−');
function scenario(cell){
  cells.forEach(el=>el.setAttribute('aria-pressed',String(el===cell)));
  const row=trials.find(r=>r.p===Number(cell.dataset.p)&&r.scale===Number(cell.dataset.scale));
  const set=(key,value)=>{find('#'+key).textContent=value};
  set('condition',Math.round(row.p*100)+'% · '+row.scale+'배 · '+row.n+'쌍');
  set('effect',cell.textContent);
  find('#effect').style.color=row.gain_pct<0?'#ffad91':'var(--green)';
  set('events',fmt(row.events)+'건 / 주문');
  set('old-time',fmt(row.baseline_s)+'초');
  set('new-time',fmt(row.adaptive_s)+'초');
  set('delta',(row.delta_s>=.005?'+':'')+fmt(row.delta_s)+'초');
  set('bounds',fmt(row.ci_low_s)+' ~ '+fmt(row.ci_high_s)+'초');
  set('triple',fmt(row.overlap_s)+'초');
  set('idle-compare',fmt(row.base_weld_idle_s)+' → '+fmt(row.new_weld_idle_s)+'초');
  set('wip-compare',fmt(row.base_mean_wip)+' → '+fmt(row.new_mean_wip)+'개');
  set('detail-condition',Math.round(row.p*100)+'% · '+row.scale+'배');
  for(const tr of document.querySelectorAll('tr[data-field]')){
    const before=row['base_'+tr.dataset.field],after=row['new_'+tr.dataset.field];
    tr.cells[1].textContent=fmt(before);
    tr.cells[2].textContent=fmt(after);
    tr.cells[3].textContent=(after-before>=.005?'+':'')+fmt(after-before);
  }
}
cells.forEach(el=>el.onclick=()=>scenario(el));
scenario(cells.find(el=>el.getAttribute('aria-pressed')==='true'));
document.querySelectorAll('[data-replay]').forEach(b=>b.onclick=()=>{
  go(Number(b.dataset.replay));b.blur();player.scrollIntoView({block:'start'});
});
function reveal(){
  clearTimeout(hideId);
  player.classList.remove('quiet');
  if(document.fullscreenElement && !video.paused)
    hideId=setTimeout(()=>player.classList.add('quiet'),1900);
}
function refresh(){
  const t=video.currentTime, length=video.duration;
  paintTiming(t); find('#elapsed').textContent=clock(t);
  if(Number.isFinite(length)){
    find('#duration').textContent='/ '+clock(length);
    seek.max=length; seek.value=t;
    seek.style.setProperty('--pct', (100*t/length)+'%');
    seek.setAttribute('aria-valuetext',clock(t)+' / '+clock(length));
  }
  const index=at.reduce((i,start,j)=>start<=t+.001?j:i,0);
  if(index===selected)return;
  if(selected!==-1)buttons[selected].removeAttribute('aria-current');
  selected=index;
  jumps.forEach(b=>{if(Number(b.dataset.jump)===index)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current')});
  const b=buttons[index];
  b.setAttribute('aria-current','step');
  find('#now').textContent=b.querySelector('span').textContent;
  find('#index').textContent=pad(index+1)+' / '+pad(at.length);
  if(!nav.matches(':hover') && !nav.matches(':focus-within')){
    const r=b.getBoundingClientRect(), n=nav.getBoundingClientRect();
    if(r.bottom>n.bottom-5||r.top<n.top+5)nav.scrollTop+=r.top-n.top-n.height/3;
  }
}
function state(){
  player.classList.toggle('playing',!video.paused);
  find('#play').setAttribute('aria-label',video.paused?'재생':'일시정지');
  reveal();
}
function resume(){
  video.play().catch(e=>{if(e.name!=='AbortError')state()});
}
function jump(t){
  if(!Number.isFinite(video.duration)){pending=t;return}
  video.currentTime=Math.max(0,Math.min(t,video.duration-.05));
  refresh();reveal();
}
function go(i){
  if(i<0||i>=buttons.length)return;
  jump(at[i]);resume();
}
function toggle(){if(video.paused)resume();else video.pause()}
async function full(){
  try{
    if(document.fullscreenElement)await document.exitFullscreen();
    else if(player.requestFullscreen)await player.requestFullscreen();
    else if(video.webkitEnterFullscreen)video.webkitEnterFullscreen();
  }catch(e){if(video.webkitEnterFullscreen)video.webkitEnterFullscreen()}
}
document.addEventListener('fullscreenchange',()=>{
  const title=document.fullscreenElement?'전체 화면 종료':'전체 화면';
  find('#full span').textContent=title;
  find('#full').setAttribute('aria-label',title);reveal();
});
player.addEventListener('pointermove',reveal);
player.addEventListener('focusin',reveal);
player.addEventListener('touchstart',reveal,{passive:true});
video.addEventListener('loadedmetadata',()=>{
  if(pending!==null){jump(pending);pending=null}
  find('#notice').hidden=true;refresh();
});
for(const name of ['timeupdate','seeked','durationchange'])video.addEventListener(name,refresh);
for(const name of ['play','pause','playing'])video.addEventListener(name,state);
function failed(){find('#notice').hidden=false}
video.addEventListener('error',failed);
video.querySelector('source:last-child').addEventListener('error',failed);
if(video.networkState===video.NETWORK_NO_SOURCE)failed();
find('#tap').onclick=find('#play').onclick=toggle;
find('#back').onclick=()=>jump(video.currentTime-5);
find('#ahead').onclick=()=>jump(video.currentTime+5);
find('#full').onclick=full;
player.addEventListener('click',e=>{if(e.detail)e.target.closest('button')?.blur()});
seek.oninput=()=>jump(+seek.value);
find('#speed').onchange=e=>{video.playbackRate=Number(e.target.value);e.target.blur();reveal()};
jumps.forEach(b=>b.onclick=()=>{
  go(Number(b.dataset.jump));b.blur();
  if(player.getBoundingClientRect().top<0)player.scrollIntoView({block:'start'});
});
buttons.forEach((b,i)=>b.onclick=()=>{
  go(i);b.blur();
  if(player.getBoundingClientRect().top<0)player.scrollIntoView({block:'start'});
});
document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||e.target.tagName==='SELECT')return;
  if(!document.fullscreenElement && player.getBoundingClientRect().bottom<0)return;
  const k=e.key.toLowerCase();
  if(k===' ' && e.target.tagName==='BUTTON' && e.target.matches(':focus-visible') && !['play','tap'].includes(e.target.id))return;
  if(k===' ')toggle();
  else if(k==='f')full();
  else if(k==='arrowright')jump(video.currentTime+5);
  else if(k==='arrowleft')jump(video.currentTime-5);
  else if(k==='pagedown')go(Math.min(selected+1,at.length-1));
  else if(k==='pageup')go(Math.max(selected-1,0));
  else if(k.length===1 && '123456789'.includes(k))go(Number(k)-1);
  else return;
  e.preventDefault();
});
state();refresh();resume();
</script>
</body></html>
''')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    root=p.parse_args().root
    (root/'index.html').write_text(build(root),encoding='utf-8')
    print('Built',root/'index.html')
