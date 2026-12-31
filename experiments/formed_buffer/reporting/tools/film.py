"""Build a wide recording. No image interpolation, external data or recreated movement."""
from panel import *
import argparse,subprocess,bisect
from collections import Counter
import numpy as np
BASE=Path(__file__).resolve().parents[1]
RAW=BASE/'raw'
OUT=BASE/'media'
V=BASE/'verification'
FPS=12
HZ=120


def highlights(plan,moments,decisions):
    '''Select only real frames, using the executed event clock, not chapter ordinals.'''
    if (plan['hz']!=HZ or plan['n']!=12 or moments[0]!=plan['begin'] or moments[-1]!=plan['end']
        or any(a>=b for a,b in zip(moments,moments[1:]))):
        raise ValueError('expected complete 12-plate capture on the 120 Hz clock')
    selected={}
    def mark(t,title):
        i=bisect.bisect_left(moments,t)
        if i>=len(moments) or moments[i]!=t or i in selected:
            raise ValueError(f'unavailable or repeated chapter at {t}: {title}')
        selected[i]=title
    def inside(lo,hi,wanted):
        # Intervals use (begin,end], but skip both boundaries for action shots.
        i=bisect.bisect_left(moments,round(wanted))
        if i==len(moments) or moments[i]>=hi:
            i=bisect.bisect_left(moments,hi)-1
        if i<0 or not lo<moments[i]<hi:
            raise ValueError(f'no recorded frame inside {lo}..{hi}')
        return moments[i]
    mark(moments[0],'작업장 · 첫 판재')
    forms=plan['forming']
    seq=plan['sequence']
    arcs=[s for s in seq if s['phase']=='WELD']
    scans=[s for s in seq if s['phase']=='RGB_SCAN']
    expected_scans={(s['part_id'],s['attempt'],s['end']) for s in scans}
    seen={(r['part_id'],r['attempt'],r['scan_step']) for r in decisions}
    if len(seen)!=len(decisions) or expected_scans!=seen:
        raise ValueError('inspection schedule and recorded exposures disagree')
    latest=max(decisions,key=lambda s:s['scan_step'])
    repairs={s['part_id']:s['scan_step'] for s in decisions if s['decision']['verdict']=='REWORK'}
    if len(repairs)!=4:
        raise ValueError('expected four inspected rework pieces')
    first=min(repairs,key=repairs.get)
    mark(repairs[first],abbr(first)+' 재용접 판정')
    mark(latest['scan_step'],abbr(latest['part_id'])+' 최종 검사 · '+latest['decision']['verdict'])
    mark(moments[-1],'최종 분류 완료')

    # For each repair, follow the carrier through the return and final dock approach.
    trips=[]
    for part,scan in sorted(repairs.items(),key=lambda item:item[1]):
        legs=sorted([s for s in seq if s['phase']=='BACK_LOADED' and s['part_id']==part],key=lambda s:s['begin'])
        if (len(legs)!=2 or legs[0]['begin']<=scan or legs[0]['end']!=legs[1]['begin'] or
                legs[0]['carrier']!=legs[1]['carrier'] or legs[0]['attempt']!=1):
            raise ValueError('unexpected loaded return '+part)
        a,b,stop,car=legs[0]['begin'],legs[0]['end'],legs[1]['end'],legs[0]['carrier']
        # First visible reverse travel starts after the in-place turn.
        t=inside(a,b,a+5*HZ)
        mark(t,f'{abbr(part)} 회송 · AMR {car}')
        trips.append((a,b,stop,car,part))

    # Use actual common windows. Forming 09/12 must start on a confirmed repair arc.
    common=[]
    for f in forms:
        for arc in arcs:
            for scan in scans:
                start=max(q['begin'] for q in (f,arc,scan))
                end=min(q['end'] for q in (f,arc,scan))
                if end>start:
                    common.append((start,end,f,arc,scan))
    common.sort(key=lambda item:item[0])
    if not common:
        raise ValueError('no simultaneous forming, welding and exposure')
    delayed=[w for w in common if w[2]['part_id'] in ('TUBE_09','TUBE_12')]
    if [w[2]['part_id'] for w in delayed]!=['TUBE_09','TUBE_12']:
        raise ValueError('missing shifted release overlap')
    focus=[]
    for start,end,f,arc,scan in [common[0],*delayed]:
        repair=arc['attempt']==2
        if f['part_id'] in ('TUBE_09','TUBE_12'):
            if not (repair and f['begin']==arc['begin'] and repairs[arc['part_id']]<start):
                raise ValueError('release and repair clocks differ')
        t=inside(start,end,start+(end-start)/3)
        name='재용접' if repair else '용접'
        mark(t,f"{f['part_id'][-2:]} 성형 · {arc['part_id'][-2:]} {name} · {scan['part_id'][-2:]} 검사")
        focus.append((start,end,t,f['part_id'],arc['part_id'],repair))

    cues={'battery':('배터리 부족 · B 우회','A 복귀 · 검사 이송'),
          'robot':('로봇 정지 · 지그 대기','로봇 복귀 · 06번 파지'),
          'machine':('성형기 고장','성형 재개 · 10번 투입')}
    if {e['kind'] for e in plan['faults']}!=set(cues):
        raise ValueError('incomplete fault record')
    stills={focus[0][2],moments[-1]}
    for fault in plan['faults']:
        begin,end=cues[fault['kind']]
        mark(fault['begin'],begin)
        mark(fault['end'],end)
        stills.add(fault['begin']+12*HZ)
    checks=[s['scan_step'] for s in decisions if s['attempt']==2]
    # The camera inset above the inspection crop always shows the actual last exposure.
    first_check=min(checks)
    if len(selected)!=17 or not stills.issubset(moments):
        raise ValueError('incomplete chapter or forecast-update coverage')
    return dict(selected=selected,trips=trips,focus=focus,stills=stills,first_check=first_check)


def repetitions(t,plan,cues,b):
    # Longer screen time is achieved only by holding the same recorded pixels.
    n=1
    if t<=0:n+=3
    if any(start<t<=end for start,end,*_ in cues['focus']):n+=6
    for a,bay,stop,car,part in cues['trips']:
        if a<t<=stop:n+=3
        if t in (a,bay,stop):n+=7
    if any(t==f['begin']+12*HZ for f in plan['faults']):n+=21
    if any(f['begin']-1400<=t<=f['end']+6600 for f in plan['faults']):n+=2
    if any(t in (f['begin'],f['end']) for f in plan['faults']):n+=21
    if t in b.labels:n+=15
    if t in b.placed:n+=6
    if t==plan['end']:n+=FPS*5
    return n


def read(p):return json.loads(p.read_bytes())
def save(p,r):p.write_text(json.dumps(r,ensure_ascii=False,indent=1),encoding='utf8')
def rows():
    records=[]
    for i,r in enumerate(csv.DictReader((RAW/'frames.csv').open())):
        t=int(r['tick'])
        assert int(r['index'])==i and r['view']=='wide' and r['state']=='RUN' and int(r['wall'])==max(0,t)
        assert not records or t>records[-1][1]
        records.append((i,t,RAW/'frames'/f'{i:05d}.png',r))
    return records
def positions(source,records):
    ticks={max(1,t) for _,t,*_ in records}
    positions={}
    with gzip.open(source.with_suffix('.world.gz')) as stream:
        for i,line in enumerate(stream,1):
            if i in ticks:
                row=json.loads(line)
                assert i==row['step']
                positions[i]=row['carriers']
    assert len(positions)==len(ticks)
    return positions
def inset(image,source,report,t):
    recent=next(((i,c) for i,c in reversed(list(enumerate(report['cycles'],1))) if c['scan_step']<=t),None)
    if not recent:return None
    i,c=recent
    if t-c['scan_step']>3460:return None
    f=source.with_suffix('.rgb')/f'{i:02d}/sensor/00004.png'
    with Image.open(f) as p:rgb=p.convert('RGB')
    o=c['scan']['observations'][-1]
    assert hashlib.sha256(rgb.tobytes()).hexdigest()==o['rgb_sha256']
    x,y=82,257
    d=ImageDraw.Draw(image)
    verdict=c['decision']['verdict']
    d.rounded_rectangle((x,y,x+380,y+176),11,fill=BG)
    label(d,x+13,y+22,abbr(c['part_id'])+('  재검사' if c['attempt']==2 else '  첫 검사'),21)
    label(d,x+365,y+22,verdict,23,ST[verdict],'rm')
    image.paste(rgb.crop((0,72,960,304)).resize((354,86),Image.Resampling.LANCZOS),(x+13,y+46))
    label(d,x+13,y+151,'비드 결손   '+str(c['scan']['gap_mm'])+' mm',21)
    label(d,x+365,y+151,'검사 영상  5 / 5',18,MUTE,'rm')
    return i
def detail(image,raw,t,b,cues,pos):
    # Copy only regions from this exact frame. All workstations remain visible.
    weld=(1124,348,1364,498)
    roll=(703,514,943,664)
    inspection=(1517,465,1757,615)
    d=ImageDraw.Draw(image)
    def crop(box,desc,y=590,col=G,caption=''):
        x=94
        d.rounded_rectangle((x-6,y-45,x+390,y+247),10,fill=BG,outline=col,width=3)
        label(d,x+10,y-25,desc+' · 동일 화면 확대',22,col,mx=250 if caption else 360)
        if caption:label(d,x+373,y-25,caption,21,INK,'rm',118)
        image.paste(raw.crop(box).convert('RGB').resize((384,240),Image.Resampling.LANCZOS),(x,y))
    if t<=0:
        crop(roll,'롤 성형',277)
    for start,end,shot,part,prior,repair in cues['focus']:
        if start<t<=end:
            crop(weld,abbr(prior)+(' 재용접' if repair else ' 용접'),277)
            crop(roll,abbr(part)+' 성형',caption='투입 조정' if repair else '')
    if cues['first_check']<=t<cues['first_check']+30*HZ:
        crop(inspection,'검사 셀')
    for start,bay,stop,car,part in cues['trips']:
        if start<t<=stop:
            # Use measured carrier coordinates for the moving crop, not predicted positions.
            u,v=project(pos['AB'.index(car)])
            if not (120<=u<=1800 and 75<=v<=1005):
                raise ValueError(f'off-screen return {part} at {t}')
            color=A if car=='A' else B
            title=abbr(part)+' · AMR '+car
            crop((u-120,v-75,u+120,v+75),title,col=color,caption='회송' if t<=bay else '도크 진입')
            d.rounded_rectangle((88,455,484,532),10,fill=BG)
            label(d,104,481,'재용접 회송',23,color)
            label(d,466,481,f'{(t-start)/HZ:.1f} / {(stop-start)/HZ:.1f}초',22,INK,'rm')
            d.rounded_rectangle((104,507,468,516),4,fill='#345263')
            width=round(364*(t-start)/(stop-start))
            d.rectangle((104,507,104+width,516),fill=color)
    for kind,box,desc,extra in [('robot',weld,'용접 셀',18),('machine',(692,532,932,682),'성형 셀',28)]:
        alert=b.alerts[kind]
        start=alert['FAULT_DETECTED']['tick']
        stop=alert['RESUMED']['tick']
        if start<=t<=stop+extra*HZ:
            crop(box,desc,col=Y if t<stop else G,caption='정지' if t<stop else '가동')


def screen(im):
    # Fixed left gantry, rear wall, roller, jig and receiver. Include all
    # original background anchors before drawing labels or magnified crops.
    a=np.asarray(im.convert('RGB'))
    def patch(x,y,w,h,test):
        p=a[y:y+h,x:x+w,:].astype(np.int16)
        r,g,b=p.transpose(2,0,1)
        return float(np.mean(test(r,g,b)))
    steel=lambda r,g,b:(b-r>19)&(g-r>6)
    return [patch(417,309,160,404,lambda r,g,b:(g-b>48)&(r-b>60)),
            patch(500,255,910,52,lambda r,g,b:(r>141)&(g>151)&(b>152)),
            patch(779,565,104,80,steel),patch(1180,381,108,75,steel),
            patch(1598,506,116,100,steel)]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('ffmpeg')
    args=ap.parse_args()
    source,=RAW.glob('formed_buffer_*.json')
    report=read(source)
    assert report['status']=='PASSED_SIMULATED_FORMED_BUFFER' and not report['errors']
    assert report['revalidation']['held']==0 and len(report['cycles'])==16
    b=Board(RAW)
    frames=rows()
    assert len(frames)==report['revalidation']['frames']
    assert frames[0][1]==-3312 and frames[-1][1]==report['revalidation']['nominal_ticks']
    assert len(b.labels)==len(b.placed)==16 and len(b.grants)==32
    poses=positions(source,frames)
    for cycle in report['cycles']:
        tick=cycle['scan_step']
        r=b.state(tick-1)[0][cycle['part_id']]
        assert r==('재검사' if cycle['attempt']==2 else '외관 검사'),(tick,r)
        assert b.state(tick)[0][cycle['part_id']]==cycle['decision']['verdict']+' 분류'
    for f in report['recovery']:
        for evt in ['FAULT_DETECTED','REPLANNED','RESOURCE_READY','RESUMED']:
            assert b.alerts[f['kind']][evt]['tick']==(f['begin'] if evt in ('FAULT_DETECTED','REPLANNED') else f['end'])
    moments=[q[1] for q in frames]
    cues=highlights(b.plan,moments,report['cycles'])
    selected=cues['selected']
    phases=('WELD','RGB_SCAN','BACK_LOADED')
    def signature(segments):
        return sorted((s['part_id'],s['phase'],s['attempt'],s['begin'],s['end'],s['carrier'])
                      for s in segments if s['phase'] in phases)
    assert signature(b.events)==signature(b.plan['sequence'])
    assert [(f['part_id'],f['begin']) for f in b.forms]==[(f['part_id'],f['begin']) for f in b.plan['forming']]
    for a,end,stop,car,part in cues['trips']:
        assert any(a<t<end and b.state(t)[1][car]==abbr(part)+' 재용접 회송' for t in moments)
    for start,end,t,part,prior,repair in cues['focus']:
        state=b.state(t)[0]
        assert state[part]=='롤 성형' and state[prior]==('재용접' if repair else '직선 용접')
    chapters=[]
    timeline=[]
    ff=[args.ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1920x1080','-framerate',str(FPS),'-i','-',
        '-an','-preset','veryfast','-crf','17','-c:v','libx264','-g','24','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'FDW_Buffer.mp4')]
    p=subprocess.Popen(ff,stdin=subprocess.PIPE)
    samples=0
    mapped=[]
    digests=[]
    inspections=Counter()
    try:
        for i,t,path,r in frames:
            with Image.open(path) as im:
                assert im.size==(1920,1080)
                coverage=screen(im)
                mapped.append(coverage)
                pos=poses[max(1,t)] if t>=1 else None
                s=b.render(t,im,pos,'기록 재생  ·  시간 압축')
                detail(s,im,t,b,cues,pos)
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            digests.append(f"{sha}  raw/frames/{path.name}")
            shot=inset(s,source,report,t)
            if shot:inspections[shot]+=1
            repeat=repetitions(t,b.plan,cues,b)
            if i in selected:
                chapters.append(dict(title=selected[i],tick=t,time_s=samples/FPS))
                s.save(V/f'scene_{len(chapters):02d}.jpg',quality=92)
            if t in cues["stills"]:s.save(V/f'wide_{t}.jpg',quality=93)
            timeline.append(dict(index=i,tick=t,sim_s=(t+3312)/120,video_frame=samples,video_s=round(samples/FPS,5),
                repeat=repeat,sensor_attempt=shot,sha256=sha))
            pixels=s.tobytes()
            for _ in range(repeat):p.stdin.write(pixels)
            samples+=repeat
            if i%200==0:print(i,t,coverage,flush=True)
    finally:
        p.stdin.close()
        if p.wait()!=0:raise RuntimeError('ffmpeg failed')
    assert len(inspections)==16 and len(chapters)==len(selected)
    assert b.state(frames[-1][1])[2]=={part:('PASS' if k=='SHIPPING' else 'FAIL') for part,k in report['summary']['terminal'].items()}
    (OUT/'frames.sha256').write_text('\n'.join(digests)+'\n',encoding='ascii')
    with (OUT/'shots.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(timeline[0]))
        writer.writeheader();writer.writerows(timeline)
    save(OUT/'chapters.json',chapters)
    coverage=np.array(mapped)
    failed=np.flatnonzero((coverage<[.06,.4,.04,.025,.04]).any(axis=1))
    summary=dict(png_count=len(frames),first_tick=moments[0],last_tick=moments[-1],fps=FPS,
        max_step_gap=int(np.diff(moments).max()),seconds=samples/FPS,samples=samples,
        chapters=len(chapters),loaded_returns=len(cues["trips"]),
        coverage_min=coverage.min(axis=0).tolist(),camera_review=failed.tolist(),sensor_frames=dict(inspections))
    save(V/'coverage.json',summary)
    print(summary)
    if len(failed):raise ValueError('screen manually for unexpected frames')
if __name__=='__main__':main()
