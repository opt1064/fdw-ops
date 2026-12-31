"""Run the upstream full RGB / contact / custody replay with an explicit two-clock check."""
from pathlib import Path
import sys,json,math,hashlib
from itertools import groupby
from scripts import replay_parallel_line as upstream
from fdw_sim.visualization import parallel_line as schedule
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization.parallel_fleet import Fleet
from scripts.replay_production_line import _match,DT
from fdw_sim.visualization import parallel_metrics
from scripts.replay_multi_line import PARTS
from fdw_sim.visualization.pipe_lift import seated_center

def verify(run):
    (path,)=run.glob('parallel_line_*.json')
    raw=json.loads(path.read_bytes())
    assert raw['status']=='PASSED_SIMULATED_PARALLEL_LINE' and not raw['errors']
    r=raw['revalidation']
    assert r==json.loads((run/'plant.json').read_bytes())
    with (run/'gates.jsonl').open()as stream:
        groups=[list(g)for k,g in groupby((json.loads(line) for line in stream),key=lambda e:e['key'])]
    assert len(groups)==len(r['gates'])==45
    skipped=0
    for g,result in zip(groups,r['gates']):
        assert [e['t']for e in g]==list(range(-30,result['held']+1))
        assert all(e['key']==result['key'] and e['wall']==e['tick']+skipped+e['t']for e in g)
        assert all(e['state']=='HOLD' and e['arc'] is False for e in g[30:-1])
        assert g[-1]['state']=='GO' and g[-1]['wall']==result['actual']
        skipped+=len(g)-31
    assert r['held']==skipped
    assert all(c['scan_physics_step']==c['scan_step']+sum(g['held'] for g in r['gates']if g['scheduled']<c['scan_step']) for c in raw['cycles'])
    # The original schedule, world and tick files use the operation clock. Only the
    # stationary intervals have their own per-step raw trace, not a second nominal operation.
    clock=raw['physics']
    assert clock['manual_step_failed'] is False
    assert clock['physics_step_backend']=='direct_physx_simulate_fetch'
    assert clock['completed_physics_steps']==r['nominal_ticks']+skipped==r['physics_ticks']
    assert clock['explicit_physics_time_sec']==r['actual_seconds']==r['physics_ticks']*DT
    fleet,route=Fleet(raw['survey']),InspectionRoute()
    plan=schedule.plan(fleet,route)
    _match(plan,raw['sequence'],'nominal')
    assert r['nominal_ticks']==max(s['end'] for s in plan)
    assert raw['dt_sec']==DT
    schedule.validate_results(raw['cycles'],raw['occupancy'])
    for c in raw['cycles']:_match('/World/'+c['part_id'],c['pipe_path'],'pipe identity')
    for s in plan:
        if s["group"]=="VISION":_match(s["end"],raw['cycles'][s["cycle"]-1]['scan_step'],'closure')
    _match(parallel_metrics.analyze(plan,raw['cycles']),raw['summary'],'unpaused plan')
    mobile=seated_center(raw['deck']['height_m'])
    upstream._layout(raw, fleet, route, mobile)
    state=upstream._World(raw['outputs'], mobile, fleet, route)
    passes,overlap=upstream._Passes(raw,state,path,False),upstream._Overlap(raw)
    # Preserve the strict upstream per-tick verdict. Collect every failed check_rest
    # during jaw opening so we can finish checking downstream RGB and custody too.
    # Do not change any raw sample, threshold or the process result.
    failures=[]
    tested=0
    strict=upstream.line.check_rest
    def collect(row,target,key):
        nonlocal tested
        if key!='source_n' or row['group']!='RELEASE':
            return strict(row,target,key)
        tested+=1
        try:
            strict(row,target,key)
        except ValueError as exc:
            nominal=round(row['time_s']/DT)
            physical=nominal+sum(g['held'] for g in r['gates'] if g['scheduled']<nominal)
            s=next(s for s in plan if s['group']=='RELEASE' and s['begin']<nominal<=s['end'])
            f=row[key]
            failures.append(dict(part=s['part_id'],attempt=s['attempt'],cycle=s['cycle'],step=nominal,
                    sim_step=physical,relative_step=nominal-s['begin'],front_N=sum(f[:2]),rear_N=sum(f[2:]),
                    max_pad_N=max(row['pads_n']),min_clamp_N=min(row['clamp_n']),
                    error_mm=1000*math.dist(row['center_m'],target),reason=str(exc)))
    from unittest.mock import patch
    with patch.object(upstream.line,'check_rest',collect):
        for step,world,segments,rows in upstream._frames(path,plan):
            state.update(step,world,segments,rows)
            for s in segments:
                if not schedule.vacant(s):passes.update(step,s,rows[s['part_id']])
            overlap.update(step,world,rows)
    assert tested==sum(s['end']-s['begin'] for s in plan if s['group']=='RELEASE')
    _match(state.occupied,raw['occupancy'],'final racks')
    _match(fleet.summary(),raw['fleet'],'amr clearance')
    return dict(verified=not failures,release_checks=tested,release_failures=failures,policy=r['policy'],scheduled=r['nominal_ticks'],physical=r['physics_ticks'],added=skipped,
        gross_per_h=raw['summary']['completed']*3600/r['actual_seconds'],good_per_h=raw['summary']['passed']*3600/r['actual_seconds'],
        events=passes.events,occupancy=state.occupied,overlap=overlap.result(),fleet=fleet.summary(),
        rgb_sectors=sum(len(c['scan']['observations']) for c in raw['cycles']),
        report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),upstream_sha256=hashlib.sha256(Path(upstream.__file__).read_bytes()).hexdigest())

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    result=verify(Path(sys.argv[1]))
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result['verified']:sys.exit(1)
