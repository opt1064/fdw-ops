"""Use the line's existing optical weld, gating PREFLOW -> WELD from PhysX feedback."""
import gzip, json, csv
from collections import deque
import numpy as np
from gate import LiveGuard, message, immediate, measurement

def guarded_seam(args, case, stimulus, tick, paths, trace, torch, pipe, model, locks, weld, report, snap):
    key=dict(order='JOB_'+case['trace'],part='TUBE_'+case['trace'],op='WELD',attempt=2)
    ctl=LiveGuard(key,'LIVE')
    history=deque(maxlen=12)
    messages=[]
    first_arc=None
    previous=None
    t=-round(sum(list(trace.DURATIONS.values())[:4])*120)
    report.update(scope="S4_006 guarded transition from preflow into optical weld, then retract",
                  arc="optical FX only",trace=case['trace'])
    with (args.out/'seam.csv').open('x',newline='') as f:
        log=csv.writer(f,lineterminator='\n')
        log.writerow('t phase step control cause streak dispatch rear_mm rms_front_sum_N rear_N min_clamp_N error_mm arc sections tcp_x tcp_y tcp_z xyz axis rails clamps pad clear locks qcmd'.replace('rms_front_sum_N','front_N').split())
        for phase,duration in trace.DURATIONS.items():
            i=0
            n=round(duration*120)
            while i<n or (phase=='PREFLOW' and not ctl.token_used):
                i+=1
                t+=1
                qcmd,angle,_,material=trace.command(paths,phase,min(i,n)/120)
                s,tcp,q,actual,fk=tick(qcmd,stimulus(case,t),1.)
                history.append(s)
                if t==case['state_acq']:
                    messages.append(message(key,t,'state',value=measurement(history),rev=1,rx=case['state_rx']))
                if t==0:
                    messages.append(message(key,t,'done',value='DONE',result=ctl.rid,rx=case['due']))
                if t==case['change']:
                    messages.append(message(key,t,'state',value=dict(measurement(history),valid=not bool(immediate(s))),rev=2,rx=case['negative_rx']))
                packet=dict(id=key,source='fixture',acq=t,rx=t,valid=True,sample=s)
                control,reason,dispatch=ctl.update(t,packet,[e for e in messages if e['rx']==t])
                # On unexpected loss during welding de-energize FX and abort, never splice two beads.
                if control=='STOP' or (phase in ('WELD','POSTFLOW','RETRACT') and control!='MOVE') or (t<0 and immediate(s)):
                    weld.fx.update(None,None,None,trace.body_pose(pipe.get_transforms()[0],weld.meters),False)
                    raise RuntimeError(f'arc disabled, abort {phase} {t} {control} {reason} {immediate(s)}')
                row=weld.update(phase,angle,material,model,np.array(q),locks,pipe,torch)
                if row['arc'] and first_arc is None:first_arc=t
                if (phase,control)!=previous:
                    previous=(phase,control)
                    print('SEAM',t,phase,control,reason,'rear',round(sum(s['rails'][2:]),3),'arc',row['arc'],flush=True)
                log.writerow([t,phase,i,control,reason,ctl.stable,dispatch,actual,sum(s['rails'][:2]),
                    sum(s['rails'][2:]),min(s['clamps']),fk,int(row['arc']),weld.count,*tcp,
                    *[json.dumps(s[k]) for k in ('xyz','axis','rails','clamps','pad','clear','locks')],json.dumps(qcmd.tolist())])
                if t in (0,12,190,327,338) or (phase=='WELD' and i in (1,180,600,1200,1800,2370)) or (phase=='RETRACT' and i==n):
                    snap(t)
    with gzip.open(args.out/'poses.json.gz','wt') as f:
        json.dump(weld.rows,f,allow_nan=False,default=lambda x:x.tolist())
    report.update(first_arc=first_arc,events=ctl.history,seam=weld.finish())
    print('SEAM_VERIFIED',report['seam']['sweep_deg'],report['seam']['bead_sections'],flush=True)
