"""Pair the two independently simulated plant runs. Do not conflate a gate with an entire action."""
import csv,hashlib,json,sys,math,gzip
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def emit(out,name,data):
    with (out/(name+'.csv')).open('x',newline='',encoding='utf8')as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)

def run(root,out):
    if not __debug__:raise RuntimeError('assertions required')
    out.mkdir(exist_ok=False,parents=True)
    runs={}
    combined=[]
    release=[]
    waits=[]
    procedures=[]
    files=['code/line.py','code/handoffs.py','code/plant_guard.py','assets.sha256','inputs/survey.json','launch.sh']
    source={k:sha(root/k) for k in files}
    for policy,d,folder in [('P','baseline','p_results'),('LIVE','plant','live_results')]:
        job=root/d
        assert (job/'status').read_text().strip()=='0'
        env=(job/'env.txt').read_text(encoding='utf8')
        assert '8265e004c97603c96e1553ffeaa53a12f8b8215f' in env and '--policy '+policy in env
        assert {k:sha(job/'source'/k) for k in files}==source
        path,=job.glob('parallel_line_*.json')
        raw=read(path)
        audit=root/'audit'/folder
        summary=read(audit/'summary.json')
        strict=read(root/'verification'/('replay_'+policy+'.json'))
        assert strict['report_sha256']==sha(path) and strict['policy']==summary['policy']==policy
        assert summary['status']=='INTEGRITY_CHECKED' and summary['admissions']==45
        assert all(sha(root/'audit'/f)==digest for f,digest in summary['code'].items())
        gates=rows(audit/'handoffs.csv')
        assert len(gates)==len(set(r['key'] for r in gates))==45
        assert len(raw['sequence'])==317 and strict['physical']==summary['physics_ticks']
        assert strict['scheduled']==summary['scheduled_ticks']==140088
        assert strict['rgb_sectors']==720
        assert math.isclose(summary['finished_per_h'],3600*summary['completed']/summary['actual_seconds'])
        assert math.isclose(summary['accepted_per_h'],3600*summary['accepted']/summary['actual_seconds'])
        plan=raw['revalidation']['gates']
        def elapsed(t):return t+sum(g['held'] for g in plan if g['scheduled']<=t)
        assert elapsed(140088)==strict['physical']
        assert len(plan)==len(gates)
        for g,r in zip(plan,gates):
            assert g['key']==r['key'] and elapsed(g['scheduled'])==int(r['go_step'])==g['actual']
        for s,m in raw['summary']['waits'].items():
            q=[x for x in raw['summary']['queue_intervals'] if x['stage']==s]
            seconds=sum(elapsed(x['end'])-elapsed(x['begin'])for x in q)/120
            assert math.isclose(sum(x['end']-x['begin']for x in q)/120,m['total_s'])
            waits.append(dict(policy=policy,stage=s,count=m['count'],nominal_total_s=m['total_s'],
                              queue_with_line_stops_s=seconds,queue_mean_s=seconds/m['count']))
        for i,s in enumerate(raw['sequence']):
            if s['group']!='RELEASE':continue
            with gzip.open(path.with_suffix('.ticks')/f'{i:04d}.jsonl.gz','rt') as f:
                data=[json.loads(z)for z in f]
            assert len(data)==360
            xyz=data[0]['center_m']
            for j,z in enumerate(data,1):
                N=z['source_n']
                tick=s['begin']+j
                err=math.dist(z['center_m'],raw['fixtures'][0]['jig']['center_parent_m'])*1e3
                bad=not(min(sum(N[:2]),sum(N[2:]))>.01 and err<3 and max(z['pads_n'])<=.01)
                release.append(dict(policy=policy,cycle=s['cycle'],part=s['part_id'],attempt=s['attempt'],
                        release_tick=j,nominal_tick=tick,physical_tick=elapsed(tick),front_N=sum(N[:2]),
                        rear_N=sum(N[2:]),clamp_min_N=min(z['clamp_n']),clamp_max_N=max(z['clamp_n']),
                        error_mm=err,shift_mm=1000*math.dist(z['center_m'],xyz),failed=int(bad)))
        bad=[z for z in release if z['policy']==policy and z['failed']]
        assert [z['physical_tick']for z in bad]==[z['sim_step'] for z in strict['release_failures']]
        assert strict['verified']==(len(bad)==0)
        assert strict['release_checks']==1440
        combined.append(dict(policy=policy,sim_s=summary['actual_seconds'],gross_h=summary['finished_per_h'],
          pass_h=summary['accepted_per_h'],mean_lead_s=summary['mean_lead_s'],physical_steps=strict['physical'],
          held_s=summary['held']/120,holds=summary['held_windows'],current_missing=summary['actual']['evidence_deficient'],
          inadmissible_physical=summary['actual']['physically_invalid'],injections=summary['corrupted_conditions'],
          approvals=summary['admissions'],onsets=summary['actuator_or_image_onsets'],
          support_eligible=summary['onset_support_denominator'],support_failures=summary['measured_onset_support_failures'],
          release_failures=len(bad),release_ticks=strict['release_checks'],full_replay_verified=strict['verified'],
          arc_ticks=summary['arc_ticks'],bad_arc_ticks=summary['arc_noncompliant'],
          classified=summary['completed'],passed=summary['accepted'],repaired=summary['rework_passes'],
          overlap_s=strict['overlap']['overlap_s'],peak_motion_held_mm=summary['peak_hold_tcp_mm']))
        runs[policy]=(raw,summary,gates,strict,rows(audit/'resource_utilization.csv'))
        for r in rows(audit/'attempts.csv'):procedures.append({'policy':policy,**r})
    (p,a,pg,ps,pu),(l,b,lg,ls,lu)=runs.values()
    for k in ['sequence','survey','synthetic_gaps_deg','dt_sec','scope','clamps','outputs']:
        assert p[k]==l[k],k
    assert ps['upstream_sha256']==ls['upstream_sha256']
    assert a['plan_hash']==b['plan_hash'] and a['code']==b['code']
    assert a['clean']==b['clean']==False
    pairs=[]
    for x,y in zip(pg,lg):
        r={k:x[k] for k in ('key','tick','fault','part','cycle','attempt','phase','successor','onset_kind')}
        assert all(v==y[k] for k,v in r.items())
        for name,item in [('P',x),('LIVE',y)]:
            for k in ('go_step','actual_proof_age_ticks','actual_evidence_ok','actual_same_tick_valid','actual_physical_ok',
              'held_observed','first_restored_tick','peak_cmd_step_from_entry_rad','peak_hold_tcp_mm',
              'arc_in_hold','measured_after_go_ticks','measured_sim_tick','at_motion_support_ok'):
                r[name+'_'+k]=item.get(k,'')
        r['added_hold_s']=(int(y['held_observed'])-int(x['held_observed']))/120
        if x['measured_sim_tick'] and y['measured_sim_tick']:
            r['onset_shift_s']=(int(y['measured_sim_tick'])-int(x['measured_sim_tick']))/120
        else:r['onset_shift_s']=None
        pairs.append(r)
    assert len([r for r in pairs if r['fault']!='clean'])==4
    util=[]
    for x,y in zip(pu,lu):
        assert x['asset']==y['asset'] and x['busy_s']==y['busy_s']
        u,v=[float(d['effective_utilization_pct']) for d in (x,y)]
        util.append(dict(asset=x['asset'],busy_s=x['busy_s'],P_pct=u,LIVE_pct=v,diff_pp=v-u))
    emit(out,'metrics',combined)
    emit(out,'handoffs',pairs)
    emit(out,'disturbances',[r for r in pairs if r['fault']!='clean'])
    emit(out,'utilization',util)
    emit(out,'release',release)
    emit(out,'attempts',procedures)
    emit(out,'queue',waits)
    result=dict(verified_matching_inputs=True,full_strict_replays_passed=ps['verified'] and ls['verified'],
        schedule_steps=len(p['sequence']),gates=len(pairs),comparison_batches=1,source_sha256=source,
        elapsed_delta_s=b['actual_seconds']-a['actual_seconds'],
        gross_loss_pct=100*(1-b['finished_per_h']/a['finished_per_h']),metrics=combined,
        same_final_occupancy=ps['occupancy']==ls['occupancy'],same_scored_decisions=ps['events']==ls['events'],
        same_number_evidence_deficient_as_shadow=a['actual']['evidence_deficient']==b['shadow_P']['evidence_deficient'])
    (out/'pair.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':run(Path.cwd(),Path(sys.argv[1]))
