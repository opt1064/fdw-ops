"""Cross-check recorded execution, previous trial and two-policy event comparison."""
import json,sys,hashlib,csv,platform
from pathlib import Path
import numpy,PIL
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'experiments'/'formed_buffer'),str(ROOT/'experiments'/'formed_auto')]
import study
A=ROOT/'analysis'
V=ROOT/'verification'
RAW=ROOT/'raw'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def record(p,x):p.write_bytes(json.dumps(x,allow_nan=False,ensure_ascii=False,indent=1).encode())
def verify():
    assert (RAW/'status').read_text().strip()=='0'
    run,=RAW.glob('formed_buffer_*.json')
    rep=read(run)
    audit=read(V/'audit.json')
    comp=read(A/'metrics.json')
    calc=read(A/'adaptive.json')
    live=read(RAW/'dynamic.json')
    assert audit['verified'] and sha(run)==audit['report_sha256']
    assert audit['physics_ticks']==audit['nominal_ticks']==410796 and not audit['held_ticks']
    assert len(rep['observations'])==16 and len(rep['authorizations'])==32
    for k in ('sequence','forming','dispatches','faults','end','begin','hz'):
        assert live[k]==calc[k],k
    assert rep['authorizations']==calc['dispatches']
    assert rep['recovery']==[dict(f,held_ticks=f['end']-f['begin']) for f in calc['faults']]
    assert audit['optics']['verdicts']==[o['decision']['verdict'] for o in calc['orders']]
    assert len(rep['cycles'])==len(rep['observations'])
    results=[]
    for c,r,s in zip(rep['cycles'],rep['observations'],calc['orders'],strict=True):
        assert all(r[k]==s[k] for k in ('tick','part_id','attempt'))
        assert r['gap_mm']==c['scan']['gap_mm'] and r['verdict']==s['decision']['verdict']
        results.append(dict(part_id=r['part_id'],attempt=r['attempt'],tick=r['tick'],
            fixed_input_mm=s['decision']['gap_mm'],observed_mm=r['gap_mm'],verdict=r['verdict']))
    with (V/'scans.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    original=read(ROOT/'input'/'adaptive_summary.json')
    assert abs(original['simulated_s']-comp['baseline']['duration_s'])<1.e-6
    assert abs(audit['total_seconds_including_first_forming']-comp['adaptive']['duration_s'])<1.e-6
    assert audit['boundary_grants']>0 and audit['optics']['image_count']==80
    checks=comp['checks']
    assert sha(ROOT/'input'/'adaptive.json')==checks['prior_sha256']
    assert sha(ROOT/'input'/'design.json')==checks['design_sha256']
    assert checks['pairs']==450 and checks['unique_seeds']==30 and checks['failures']==0
    assert len(list((A/'traces').glob('*.json.gz')))==checks['distinct_traces']
    assert len(rep['forecast_updates'])==3 and audit['boundary_grants']==184
    assert audit['overlap']['three_station_seconds']==comp['adaptive']['overlap_seconds']['form_arc_scan']
    assert audit['recovery']['weld_ledger']==comp['adaptive']['weld_ledger']
    assert audit['recovery']['background'] and read(V/'background.json')['verified']
    obs={(q['part_id'],q['attempt']):{k:v for k,v in q.items() if k!='tick'} for q in rep['observations']}
    ms,ds=study.run_pair(study.new.OUTAGES,obs)
    for k,d,m in zip(('baseline','adaptive'),ds,ms):
        expected=read(A/(k+'.json'))
        assert all(expected[n]==d[n] for n in ('sequence','dispatches','forming','faults','end','begin','hz'))
        assert m['duration_s']==comp[k]['duration_s']
    record(V/'live_sensitivity.json',dict(observed=rep['observations'],matched_actions=True,
         prior_s=ms[0]['duration_s'],adaptive_s=ms[1]['duration_s']))
    if (ROOT/'comparison').is_dir():
        assert all(sha(p)==sha(A/p.relative_to(ROOT/'comparison')) for p in (ROOT/'comparison').rglob('*') if p.is_file())
    assert read(V/'replay.json')['cpu_replay_passed']
    assert 'Ran 21 tests' in (V/'tests.txt').read_text(encoding='utf-8-sig') and (V/'tests.txt').read_text(encoding='utf-8-sig').strip().endswith('OK')
    items={}
    mismatch=[]
    for line in (RAW/'env.txt').read_text(encoding='utf-8').splitlines():
        if len(line)<70 or line[64:66]!='  ' or '/source/' not in line:continue
        h,n=line.split('  ',1)
        f=(ROOT/'experiments'/n.split('/source/',1)[1]).resolve()
        rel=f.relative_to(ROOT/'experiments').as_posix()
        if sha(f)==h:items[rel]=h
        else:
            assert sha(V/'launch'/rel)==h,rel
            mismatch.append(rel)
    assert {'formed_buffer/line.py','formed_buffer/buffer_control.py','formed_buffer/buffered.py','formed_buffer/run.sh','formed_auto/dispatch.py','formed_auto/runtime12.py'}<=items.keys()
    (V/'input_hashes.txt').write_bytes(''.join(h+'  '+n+'\n' for n,h in items.items()).encode())
    raw=(V/'raw_hashes.txt').read_text().splitlines()
    for row in raw:
        h,p=row.split('  ')
        assert sha(RAW/p)==h,p
    assert sha(A/'baseline.json')==sha(ROOT/'input'/'adaptive.json')
    assert read(V/'experiment_suites.json')['passed']==204
    # The two physical lots have different measurement streams. Require
    # matching identities, scan counts and decisions, not identical RGB pixels.
    prior=read(V/'previous_run_reaudit.json')
    assert prior['verified'] and prior['report_sha256']==original['sha256']
    assert prior['recovery']['weld_ledger']==comp['baseline']['weld_ledger']
    assert prior['terminal_by_part']==audit['terminal_by_part']
    assert prior['overlap']['three_station_seconds']==audit['overlap']['three_station_seconds']
    assert prior['attempts']==audit['attempts']==16
    table=[]
    for before,after in zip(original['observations'],results,strict=True):
        assert all(before[k]==after[k] for k in ('part_id','attempt','verdict'))
        table.append(dict(part_id=after['part_id'],attempt=after['attempt'],verdict=after['verdict'],
                          prior_tick=before['tick'],new_tick=after['tick'],
                          prior_mm=before['observed_mm'],new_mm=after['observed_mm']))
    with (V/'physical_pairs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    out=dict(filename=run.name,sha256=sha(run),actual_isaac_lots_new=1,prior_lot_sha256=original['sha256'],
        des_policies=2,des_conditions=15,des_pairs=450,independent_seeds=30,independent_orders=1,scope=audit['scope'],
        simulated_s=audit['total_seconds_including_first_forming'],steps=audit['physics_ticks'],
        commands_match=True,completed=rep['summary'],physical_metrics=audit['metrics'],dispatch=audit['dispatch'],
        observations=results,changed_gap_count=sum(r['fixed_input_mm']!=r['observed_mm'] for r in results),
        changed_verdict_count=0,physical_gap_changes=sum(x['prior_mm']!=x['new_mm'] for x in table),
        prior_isaac_lots_reaudited=1,overlap=audit['overlap'],faults=audit['recovery'],raw_files=len(raw),
        closest_m=audit['world']['min_amr_separation_m'],gates=audit['boundary_grants'],
        hashes_matched=len(items),changed_auxiliary_files_since_launch=mismatch,
        offline_environment=dict(os=platform.platform(),python=platform.python_version(),numpy=numpy.__version__,pillow=PIL.__version__))
    assert rep['status']=='PASSED_SIMULATED_FORMED_BUFFER'
    inv=audit['recovery']['inventory']
    assert abs(inv['mean_wip']-comp['adaptive']['mean_wip'])<1.e-6
    assert len(audit['recovery']['loaded_returns'])==4
    record(V/'summary.json',out)
    print('raw files',len(raw),'changed gaps',out['changed_gap_count'],'offline differences',mismatch)
if __name__=='__main__':verify()
