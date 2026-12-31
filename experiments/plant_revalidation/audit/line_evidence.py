"""Independent acquisition, motion, camera and production checks. Uses Pillow for full RGB mode."""
from oracle import (HZ, PLAN, NOMINAL, LAYOUT, SLOTS,VERDICTS,require,close,match_subset,
                    raw,observation,acceptable,read_phase)
import csv
import gzip
import json
import hashlib
import math
import statistics
from collections import Counter


def write_csv(path,rows):
    names=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,names,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def pixels(path,report_hash,calibration,expected_sector):
    from PIL import Image
    with Image.open(path) as frame:
        require(frame.size==(960,540) and frame.mode=='RGB',str(path))
        require(hashlib.sha256(frame.tobytes()).hexdigest()==report_hash,
                'RGB pixel hash mismatch at '+path.name)
        # Recompute optical index and ridge width from actual RGB pixel values.
        ax,ay,az=calibration['center_camera_m']
        scale=calibration['focal_px']/(-az-.05285)
        cx=479.5+ax*scale
        sy=round(269.5-ay*scale)
        codes=[]
        px=frame.load()
        for slot in range(10):
            x=round(cx+(47+7*(slot+.5))*scale*.001)
            codes.append(statistics.median(ch for i in range(x-5,x+6)
                                           for j in range(sy-1,sy+2) for ch in px[i,j]))
        threshold=(codes[0]+codes[1])/2
        require(codes[0]-codes[1]>=95 and
                min(abs(x-threshold) for x in codes[2:])>=.2*(codes[0]-codes[1]),
                'low-contrast optical encoder')
        sector=sum(2**i for i,x in enumerate(codes[2:]) if x>threshold)
        require(sector==expected_sector,'optical index or image order mismatch')
        def copper(r,g,b):
            return r>90 and r>1.18*g and g>1.2*b
        return sum(sum(copper(*px[i,j]) for j in range(sy-2,sy+3))>=3
                   for i in range(round(cx)-60,round(cx)+61))


def prior_delay(rows,tick):
    return sum(r['held_observed'] for r in rows if r['tick']<tick)


def product_evidence(stem,report,gates,baseline,check_rgb):
    out=[]
    require(len(report['cycles'])==4,'expected four processing attempts')
    for k,c in enumerate(report['cycles'],1):
        scan=c['scan']
        op=c['decision']
        task=next(z for z in PLAN if z['cycle']==k and z['group']=='VISION')
        cut=task['end']
        part=task['part_id']
        require(c['attempt']==task['attempt'] and c['part_id']==part==scan['part_id']==op['part_id'] and
                c['pipe_path']==scan['pipe_path']==c['welding']['pipe_path']=='/World/'+part,
                'pipe identity or attempt changed')
        require(c['scan_step']==cut,'nominal camera closure')
        sim_cut=cut+prior_delay(gates,cut)
        if not baseline:
            require(c['scan_physics_step']==sim_cut,'actual camera closure')
        require(scan['valid'] and scan['closure_sector']==0 and scan['sectors']==180 and
                scan['sample_ticks']==list(range(1,3600,20))+[3600] and
                len(scan['observations'])==180,'bad inspection timing or coverage')
        cam=stem.with_suffix('.rgb')/f'{k:02d}'
        widths=[]
        image_hash=set()
        for j,s in enumerate(scan['observations']):
            require(s['sector']==s['image_index']==j and 0<=s['width_px']<=34,'sector or width')
            if check_rgb:
                width=pixels(cam/'sensor'/f'{j:05d}.png',s['rgb_sha256'],c['calibration'],j)
                require(width==s['width_px'],'ridge width mismatch')
            widths.append(s['width_px'])
            image_hash.add(s['rgb_sha256'])
        require(len(image_hash)==180,'duplicate RGB within pass')
        if check_rgb:
            pixels(cam/'closure.png',scan['closure_sha256'],c['calibration'],0)
        miss=sum(w<10 for w in widths)
        score=max(0.,1-miss*(math.tau*52.5/180)/40)
        verdict='PASS' if score>=.85 else 'REWORK' if score>=.65 else 'FAIL'
        require(scan['missing_sectors']==miss and close(score,scan['score']) and
                close(op['score'],score) and op['verdict']==verdict==VERDICTS[k-1] and
                op['release_eligible']==(verdict=='PASS') and c['slot']==SLOTS[k-1],
                'score, route or disposition')
        for field in ('loading','coupling','welding','delivery','sorting')+(
                ('supply',) if k<4 else ())+ (('rework_pickup',) if k==1 else ()):
            require(c[field]['status'].startswith('PASSED_SIMULATED_') and not c[field]['errors'],
                    'incomplete stage '+field)
        if k==4:
            require(c['welding']['retained_original_bead'] is True,'repair lost original bead')
        weld=next(z for z in PLAN if z['cycle']==k and z['phase']=='WELD')
        pos=PLAN.index(weld)
        raw_rows=read_phase(stem,pos)
        arcs=[row for row in c['weld_samples'] if row['arc']]
        require(len(arcs)==len(raw_rows)==2400,'arc count')
        require(all(r['arc']==(r['phase']=='WELD') for r in c['weld_samples']),'FX activity')
        bad=0
        for arc,r in zip(arcs,raw_rows):
            a=raw(PLAN[pos-1],r)
            require(close(arc['q_rad'],r['q_rad']),'misaligned arm trace')
            bad+=not acceptable(observation(PLAN[pos-1],a),True)
        arc_start=weld['begin']+1+prior_delay(gates,weld['begin']+1)
        item=next(z for z in gates if z['tick']==weld['begin'])
        require(item['go_step']+1==arc_start,'arc phase must start after GO')
        end=next(s['end'] for s in PLAN if s['cycle']==k and s['phase']=='RETRACT_OPEN' and s['group']=='SORT')
        out.append(dict(part=part,cycle=k,attempt=c['attempt'],verdict=verdict,slot=c['slot'],
                        missing_sectors=miss,score=score,scan_end_sim_step=sim_cut,
                        sectors=180,decoded_rgb_including_closure=181 if check_rgb else 0,
                        arc_samples=len(arcs),first_fx_step=arc_start,arc_contact_violations=bad,
                        sort_complete_step=end+prior_delay(gates,end+1)))
    require(report['occupancy']=={c['slot']:c['part'] for c in out[1:]},'final rack state')
    return out


def audit_world(stem,windows):
    path=stem.with_suffix('.world.gz')
    require(path.exists(),'world record missing')
    samples={}
    for i,raw_rows in windows.items():
        s=PLAN[i]
        for t,(row,_) in enumerate(raw_rows,s['end']-30):
            samples[t]=(s,row)
    count=0
    with gzip.open(path,'rb') as f:
        for count,raw_world in enumerate(f,1):
            w=json.loads(raw_world)
            require(w['step']==count and set(w['tubes'])=={'TUBE_01','TUBE_02','TUBE_03'},
                    'world sample mismatch')
            if count in samples:
                s,r=samples[count]
                tube=w['tubes'][s['part_id']]
                require(tube['kind']=='active' and all(r[k]==tube[k] for k in ('center_m','axis','pads_n'))
                        and all(r[k]==w[k] for k in ('q_rad','receiver_rad')),
                        'phase and world stream differ')
                if s['carrier']:
                    require(w['carriers'][int(s['carrier']=='B')]==[*r['cradle_m'],r['yaw_rad']],
                            'cradle ID mismatch')
    require(count==NOMINAL,'incomplete world stream')
    return count


def events(stem):
    events=[json.loads(x) for x in stem.with_suffix('.events.jsonl').read_bytes().splitlines()]
    for tag in ['PHASE_STARTED','PHASE_DONE']:
        items=[p for p in events if p['event']==tag]
        require(sorted(p['number'] for p in items)==list(range(len(PLAN))),'phase count')
        for item in items:
            match_subset(item,PLAN[item['number']],tag)
    for tag in ['RACK_SELECTED','RACK_CONFIRMED']:
        states=[(z['part_id'],z['slot']) for z in events if z['event']==tag]
        require(states==list(zip(['TUBE_01','TUBE_02','TUBE_03','TUBE_01'],SLOTS)),tag)
    return len(events)


def frames(folder,rows,num,partial):
    if not (folder/'frames.csv').exists() and partial:
        return {}
    items=list(csv.DictReader((folder/'frames.csv').open(encoding='utf8')))
    if not partial:
        require(num==len(items),'capture count mismatch')
    last=0
    holds=0
    present=0
    for index,r in enumerate(items):
        t=int(r['tick'])
        step=int(r['wall'])
        require(index==int(r['index']) and step>=last,'unordered image')
        offset=step-t-prior_delay(rows,t)
        last=step
        if r['state']=='HOLD':
            match=next((q for q in rows if q['tick']==t),None)
            require(match and 0<=offset<match['held_observed'] and r['fault']==match['fault'],
                    'capture hold clock mismatch')
            holds+=1
        else:
            require(0==step-t-prior_delay(rows,t+1),'capture clock mismatch')
        f=folder/'frames'/f'{index:05d}.png'
        if f.is_file():
            with f.open('rb') as img:
                require(img.read(8)==b'\x89PNG\r\n\x1a\n','invalid image')
                img.seek(-12,2)
                require(img.read(8)==b'\x00\x00\x00\x00IEND','incomplete PNG')
            present+=1
    return dict(frame_log_rows=len(items),hold_frame_rows=holds,complete_png_files=present)


def complete(folder,stem,windows,rows,baseline,check_rgb,check_world):
    m=json.loads(stem.read_bytes())
    require(m['status']=='PASSED_SIMULATED_PARALLEL_LINE' and not m['errors'],'reported failure')
    require(m['sequence']==PLAN and close(m['dt_sec'],1/HZ),'schedule or physics timestep changed')
    require(all(r.get('go_step') is not None for r in rows),'some handoffs did not start')
    held=sum(r['held_observed'] for r in rows)
    total=NOMINAL+held
    require(m['physics']['completed_physics_steps']==total and
            close(m['physics']['explicit_physics_time_sec'],total/HZ) and
            m['physics']['manual_step_failed'] is False,'physical clock mismatch')
    event_count=events(stem)
    world_count=audit_world(stem,windows) if check_world else None
    receipts=product_evidence(stem,m,rows,baseline,check_rgb)
    green=sum(r['verdict']=='PASS' for r in receipts)
    throughput=3*3600*HZ/total
    green_rate=green*3600*HZ/total
    data=dict(nominal_ticks=NOMINAL,physics_ticks=total,held=held,nominal_seconds=NOMINAL/HZ,
              actual_seconds=total/HZ,finished_per_h=throughput,accepted_per_h=green_rate)
    if not baseline:
        plant=json.loads((folder/'plant.json').read_bytes())
        require(plant==m['revalidation'],'plant summary mismatch')
        match_subset(plant,data,'production clock')
        require(len(plant['gates'])==len(rows),'reported gate count')
        for g,r in zip(plant['gates'],rows):
            require((g['key'],g['actual'],g['held'],g['proof'],g['scheduled'],g['fault'])==
                    (r['key'],r['go_step'],r['held_observed'],r['proof_local'],r['tick'],r['fault']),
                    'reported gate mismatch')
        data.update(frames(folder,rows,plant['frames'],False))
        if (folder/'status').exists():
            require(int((folder/'status').read_text().strip())==0,'nonzero exit')
    resources=[]
    for name,x in m['summary']['resources'].items():
        resources.append(dict(asset=name,busy_s=x['busy_s'],baseline_denominator_s=NOMINAL/HZ,
                              actual_denominator_s=total/HZ,nominal_utilization_pct=100*x['busy_s']*HZ/NOMINAL,
                              effective_utilization_pct=100*x['busy_s']*HZ/total))
    require(len(rows)==45 and sum(r['onset_kind']=='terminal_rack' for r in rows)==1 and
            sum(r.get('measured_after_go_ticks') is not None for r in rows)==44,'successor evidence incomplete')
    data.update(events=event_count,world_rows=world_count,completed=3,accepted=green,
                inspections=len(receipts),rework_passes=1,decoded_rgb_including_closure=sum(
                    r['decoded_rgb_including_closure'] for r in receipts),
                arc_ticks=sum(r['arc_samples'] for r in receipts),
                arc_noncompliant=sum(r['arc_contact_violations']for r in receipts),
                throughput_loss_pct_vs_unheld=100*held/total,
                mean_lead_s=sum(r['sort_complete_step']for r in receipts[1:])/HZ/3)
    return data,receipts,resources
