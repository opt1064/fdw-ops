"""Re-evaluate the axial batch using the existing per-tick contact and custody checks.
The retained layout, phase and two-clock tests derive from scripts/replay_multi_line.py,
scripts/replay_parallel_line.py and experiments/plant_revalidation/checks/replay_plant.py.
The stationary longitudinal camera and axial weld are verified in mm.
"""
import hashlib, math, sys, json
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import numpy as np
sys.path[0:0]=[str(Path(__file__).resolve().parent/'code'),str(Path(__file__).resolve().parents[2])]
from scripts import replay_parallel_line as upstream
from scripts import replay_multi_line as multi, replay_production_line as line
from scripts.replay_multi_line import PARTS
from scripts.replay_production_line import BASE, DT, SEAT, _match
from fdw_sim.visualization import multi_line as batch, multi_motion as motion, multi_supply as supply
from fdw_sim.visualization import inspection_transfer as delivery, pipe_transfer, sort_transfer
from fdw_sim.visualization import parallel_line as schedule, parallel_metrics
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization.parallel_fleet import Fleet, ROOT_B
from fdw_sim.visualization.pipe_lift import seated_center
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
from fdw_sim.visualization.production_line import FeedingAudit
from fdw_sim.visualization.line_camera import _calibrate
import axial_evidence as axial
from axial_vision import replay_scan, GAPS_MM, SAMPLE_TICKS, FOCAL_MM, SIZE
from plant_guard import Guard
from forming import WIDTH, blank, N


def _common(report, mobile):
    _match(GAPS_MM, report["synthetic_gaps_mm"], "optical controls")
    _match(PIPE_BASE_XYZ_M, report["stage_origin_m"], "stage origin")
    _match(mobile.tolist(), report["mobile_seat_m"], "carrier")
    _match(BASE.tolist(), report["station"]["base_m"], "inspection base")
    _match(SEAT.tolist(), report["station"]["seat_m"], "inspection seat")
    outputs, forks, fixtures = report["outputs"], report["feeders"], report["fixtures"]
    if (set(outputs) != set(motion.RACKS) or len(forks) != len(PARTS) or len(fixtures) != len(PARTS)
            or report["automatic_rework"] is not True or report["max_repair_passes"] != 1
            or any(report[k] is not False for k in ("rotation_commanded", "wheel_physics_verified",
                                                     "real_weld_quality_verified", "physical_shipment_verified"))):
        raise ValueError("invalid rack, feeder or simulation scope")
    labels = ("FrontLeft", "FrontRight", "RearLeft", "RearRight")
    jig = fixtures[0]["jig"]
    for seat in (jig, report["cradle"], report["station"], *outputs.values()):
        if (seat["physical"] is not True or seat["pipe_radius_m"] != .0525 or seat["pipe_length_m"] != .525
                or seat["support_paths"] != [seat["root_path"]+"/"+side for side in labels]):
            raise ValueError("invalid support geometry")
    for slot, coords in motion.RACKS.items():
        rack = outputs[slot]
        _match("/World/SortRacks/"+slot, rack["root_path"], "rack identity")
        _match((BASE+delivery.TURN @ coords).tolist(), rack["center_stage_m"], "rack position")
    starts = supply.fork_centers(mobile, 0, "INFEED_SETTLE", 0.)
    for i, (part, body, fork) in enumerate(zip(PARTS, fixtures, forks)):
        _match(starts[i].tolist(), fork["initial_fork_m"], "initial fork")
        name = "/World/Infeed"+(str(i) if i else "")
        if (body["block_path"] != "/World/"+part or fork["block_path"] != body["block_path"]
                or body["mass_kg"] != .25 or body["gravity_m_s2"] != 9.81
                or body["pipe_attachment"] is not False or body["pipe_pose_writes_during_test"] is not False
                or fork["body_path"] != name or fork["support_paths"] != [name+"/"+side for side in labels]
                or body["support_paths"] != jig["support_paths"]
                or body["target_support_paths"] != (report["cradle"]["support_paths"]
                +report["station"]["support_paths"]+report["clamps"]["pad_paths"]+fork["support_paths"]
                +[p for slot in motion.RACKS for p in outputs[slot]["support_paths"]])):
            raise ValueError("invalid pipe identity, attachment or contact channels")


def _layout(report, fleet, route, mobile):
    # Check the four additional force channels before delegating the common
    # single-carrier layout. Never discard an unexpected support channel.
    first = report["cradle"]
    _match("/World/Carrier/Cradle", first["root_path"], "first cradle")
    second = dict(first, root_path=ROOT_B+"/Cradle")
    for key in ("support_paths", "collider_paths"):
        second[key] = [p.replace("/World/Carrier/", ROOT_B+"/", 1) for p in first[key]]
    _match(second, report["cradle_b"], "second cradle")
    bodies = []
    for body in report["fixtures"]:
        paths = body["target_support_paths"]
        _match(second["support_paths"], paths[-4:], "second cradle channels")
        bodies.append(dict(body, target_support_paths=paths[:-4]))
    _common(dict(report, fixtures=bodies), mobile)
    survey = report["survey"]
    _match(fleet.feeds[0].audit(survey), report["supply_route"], "supply route")
    multi._check_envelope(survey["navigation"], survey["bays"], report["supply_route"]["obstacle_inflation_m"])
    _match(route.audit(survey), report["route"], "inspection route")
    _match(fleet.audit, report["fleet_plan"], "two-carrier survey")



def _weld(cycle, rows, path, n):
    weld=cycle['weld_samples']
    assert len(weld)==len(rows)
    rec=json.loads((path.parent/f'pass_{n}.json').read_bytes())
    assert rec==dict(part=cycle['part_id'],attempt=cycle['attempt'],result=cycle['welding'],samples=weld)
    for i,(r,w) in enumerate(zip(rows,weld)):
        body=np.array(w['body_pose'])
        assert r["phase"]==w["phase"] and w["time_s"]==(i+1)*DT and r["q_rad"]==w["q_rad"]
        assert math.dist(r['center_m'],body[:3,3])<1e-8 and math.dist(r['axis'],body[:3,1])<1e-8
        assert all(r[k]==w[k] for k in ('locks','source_n','clamp_n','pads_n'))
        assert r["torch_mount_error_m"]==w["mount_error_m"] and r["torch_mount_error_rad"]==w["mount_error_rad"]
        assert 0<=w["display_error_m"]<.0001 and 0<=w["fk_tcp_error_m"]<.001
        _match(math.dist(w["tcp_m"],w["fk_tcp_m"]),w["fk_tcp_error_m"],"FK")
        _match(math.dist(w["tcp_m"],r["torch_tcp_m"]),w["display_error_m"],"displayed TCP")
    result=axial.summary(weld,DT)
    gap=GAPS_MM[cycle['part_id']]
    repair=cycle['attempt']==2
    result.update(pipe_path=cycle['pipe_path'],synthetic_gap_mm=0 if repair else gap,
                  retained_original_bead=repair,bead_sections=gap if repair else 525-gap,
                  bead_total_sections=525 if repair else 525-gap)
    _match(result,cycle['welding'],'weld metrics')


def _vision(cycle, clear, rows, camera, directory, strips):
    scan=cycle['scan']
    assert len(rows)==3600 and scan['visual_seam_rotation'] is False
    assert scan['attempt']==cycle['attempt']
    assert [o['tick'] for o in scan['observations']]==list(SAMPLE_TICKS)
    drift=max(math.dist(r['center_m'],rows[0]['center_m']) for r in rows)
    chord=max(math.dist(r['axis'],rows[0]['axis']) for r in rows)
    assert drift<=.00005 and chord<=.001
    _match(drift,scan['max_center_drift_m'],'inspection drift')
    _match(2*math.asin(.5*chord),scan['max_axis_drift_rad'],'inspection axis')
    for o in scan['observations']:
        row=rows[o['tick']-1]
        cal=o['calibration']
        body=np.array(cal['measured_pipe_pose_m'])
        assert math.dist(row['center_m'],body[:3,3])<1e-8 and math.dist(row['axis'],body[:3,1])<1e-8
        _match(cycle['calibration']['camera_to_scene'],cal['camera_to_scene'],'fixed camera')
        assert abs(cal['focal_px']-FOCAL_MM*SIZE[0]/20.955)<.001
        model=_calibrate(np.array(cal['camera_to_scene']),body,cal['focal_px'],camera)
        model['focal_length_mm']=FOCAL_MM
        _match(model,cal,'camera transform')
    order=replay_scan(scan,directory)
    _match(order,cycle['decision'],'RGB release')
    return order


class _Passes:
    """Accumulate only unfinished checks, independently for each simultaneous part."""
    def __init__(self, report, state, path, strips):
        self.report, self.state, self.path, self.strips = report, state, path, strips
        self.buffers = defaultdict(lambda: defaultdict(list))
        self.ends = {(s["cycle"], s["group"]): s["end"] for s in report["sequence"]
                     if not schedule.vacant(s)}
        self.events = []

    def update(self, step, s, row):
        turn, group, part = s["cycle"], s["group"], s["part_id"]
        if group in ("INDEX", "RESET"):
            return
        groups = self.buffers[turn]
        groups[group].append(row)
        cycle = self.report["cycles"][turn-1]
        mobile = self.state.mobile
        if group == "SUPPLY" and step == s["end"]:
            feed = self.state.fleet.feeds[PARTS.index(part)]
            inbound = feed.check(groups[group], mobile, DT)
        if step != self.ends[turn, group] or group in ("COUPLE", "TRACE", "RETURN", "CLEAR"):
            return
        rows = groups.pop(group)
        if group == "SUPPLY":
            _match(inbound, cycle["supply"], "supply")
        elif group == "LOAD":
            audit = FeedingAudit(DT, mobile, pipe_transfer.TARGET, pipe_transfer.TRAVEL_Z)
            _match(line._transfer(rows, audit), cycle["loading"], "loading")
        elif group == "RELEASE":
            _match(line._tools(dict(groups, RELEASE=rows)), cycle["coupling"], "tool exchange")
            _weld(cycle,groups["TRACE"],self.path,turn)
            groups.clear()
        elif group == "DELIVER":
            _match(line._delivery(rows), cycle["delivery"], "delivery")
        elif group == "VISION":
            directory = self.path.with_suffix(".rgb")/f"{turn:02d}"
            order = _vision(cycle, groups.pop("CLEAR"), rows, self.report["station"]["camera_path"],
                            directory, self.strips)
            slot = batch.slot_for(order, part, self.state.occupied)
            _match(slot, cycle["slot"], "available rack")
            self.events.append(dict(part_id=part, attempt=cycle["attempt"], verdict=order["verdict"],
                                    slot=slot, score=order["score"], gap_mm=cycle["scan"]["gap_mm"]))
        elif group == "SORT":
            slot = cycle["slot"]
            audit = FeedingAudit(DT, sort_transfer.SEAT, motion.RACKS[slot], sort_transfer.TRAVEL_Z, BASE, slot)
            _match(line._transfer(rows, audit), cycle["sorting"], "sorting")
            last = rows[-1]
            batch.check_parked(last["center_m"], last["axis"], last["pads_n"], last["rack_n"][slot],
                               self.state.outputs[slot]["center_stage_m"])
            self.state.occupied[slot] = part
        elif group == "RELOAD":
            audit = motion.ReturnAudit(DT, BASE, mobile)
            _match(line._transfer(rows, audit), cycle["rework_pickup"], "rework pickup")
            if self.state.occupied.pop("REWELD") != part:
                raise ValueError("rework pickup changed pipe identity")
        elif group == "BACK":
            _match(max(map(batch.back_loaded, rows)), cycle["max_rework_drift_m"], "return drift")
        else:
            raise ValueError(f"unsupported parallel operation {group}")



def _forming(raw,run):
    series=raw['forming']
    assert series==json.loads((run/'forming.json').read_bytes())
    assert series['body_paths']==['/World/'+p for p in PARTS]
    assert series['info']['parts']==series['body_paths']
    for i,(center,fork,fixture) in enumerate(zip(series['info']['centers_m'],raw['feeders'],raw['fixtures'])):
        _match((np.asarray(fork['initial_fork_m'])+[0.,0.,fixture['initial_clearance_m']]).tolist(),center,'handoff')
    values=series['samples']
    assert len(values)==97 and series['duration_s']==raw['revalidation']['forming_seconds']==12.
    last=0.
    for i,r in enumerate(values):
        s=r['sample']
        assert r['frame']==i and r['seconds']==i/8 and s['u']==i/96
        b=s['curvature_fraction']
        assert last<=b<=1 and abs(s['neutral_arc_mm']-WIDTH*1.e3)<.0001
        pts=blank(b)
        _match(float(pts[N,0]*2000),s['opening_mm'],'sheet edge opening')
        last=b
    assert values[0]['sample']['curvature_fraction']==0 and last==1 and s['lift_mm']==0
    assert abs(s['opening_mm']-2)<1.e-6 and s['handoff']
    assert raw['longitudinal_seam'] and not raw['plasticity_solved']


def verify(run):
    (path,)=run.glob('axial_line_*.json')
    raw=json.loads(path.read_bytes())
    assert raw['status']=='PASSED_SIMULATED_AXIAL_LINE' and not raw['errors']
    _forming(raw,run)
    r=raw['revalidation']
    assert abs(r['total_s']-r['forming_seconds']-r['actual_seconds'])<1.e-7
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
        ctl=Guard(r['policy'],result['key'])
        for event in g:
            assert ctl.update(event['t'],event['packets'])==event['state']
            assert ctl.proof==event['proof']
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
    axial.validate(raw['cycles'],raw['occupancy'])
    for c in raw['cycles']:_match('/World/'+c['part_id'],c['pipe_path'],'pipe identity')
    for s in plan:
        if s["group"]=="VISION":_match(s["end"],raw['cycles'][s["cycle"]-1]['scan_step'],'closure')
    _match(parallel_metrics.analyze(plan,raw['cycles']),raw['summary'],'unpaused plan')
    mobile=seated_center(raw['deck']['height_m'])
    _layout(raw, fleet, route, mobile)
    state=upstream._World(raw['outputs'], mobile, fleet, route)
    passes,overlap=_Passes(raw,state,path,False),upstream._Overlap(raw)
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
        gross_per_h=raw['summary']['completed']*3600/r['total_s'],good_per_h=raw['summary']['passed']*3600/r['total_s'],
        events=passes.events,occupancy=state.occupied,overlap={k.replace('sectors','exposures'):v for k,v in overlap.result().items()},fleet=fleet.summary(),
        rgb_exposures=sum(len(c['scan']['observations']) for c in raw['cycles']),
        report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),upstream_sha256=hashlib.sha256(Path(upstream.__file__).read_bytes()).hexdigest())

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):result=verify(Path(sys.argv[1]))
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result['verified']:sys.exit(1)
