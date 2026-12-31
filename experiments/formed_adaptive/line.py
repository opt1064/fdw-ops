"""Roll-form blanks, transport, trace a longitudinal butt joint and inspect the same objects."""
import gzip
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path.cwd()
import csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'formed_parallel'/'code'))
from handoffs import Barrier,condition,hold_channels,FAULTS
sys.path.insert(0, str(ROOT))


def run(app, args, log, report):
    import numpy as np
    from pxr import Gf, PhysicsSchemaTools, UsdGeom, UsdPhysics
    import omni.usd
    import omni.physics.tensors
    import omni.physx
    import omni.timeline
    from isaacsim.core.api import World
    from omni.physx.bindings._physx import ContactEventType
    from fdw_sim.visualization.robot_loader import get_isaac_assets_root, resolve_robot_usd_path, ROBOT_CATALOG
    from fdw_sim.visualization.gripper_mount_test import mount_fanuc_gripper
    from fdw_sim.visualization.mounted_arm_motion_test import UsdMountedArmModel
    from fdw_sim.visualization.tool_diagnostics import load_tool_configuration
    from fdw_sim.visualization.gripper_motion_test import (
        inspect_motion_prerequisites, bind_live_gripper, compose_gripper_experiment,
        ensure_physx_attachment, NativeGripperArticulation, ManualPhysxStepper, PrimaryPositionServo)
    import payload, shell
    from payload import ContactEvidence, FeedingAudit
    from fdw_sim.visualization.pipe_lift import initialize_arm, build_experiment
    from fdw_sim.visualization.scene_builder import SceneBuilder, SceneConfig
    from fdw_sim.visualization.pipe_transfer import monitor_environment
    from fdw_sim.visualization import tool_change as change
    import axial_path as trace
    import axial_evidence as evidence_axial
    from forming import FormingCell
    from fdw_sim.visualization.tool_rack import build_rack
    from fdw_sim.visualization import inspection_transfer as trial
    from fdw_sim.visualization.inspection_bench import build_inspection_bench
    from formed_delivery import InspectionEvidence
    from fdw_sim.visualization.inspection_receiver import build_receiver
    from fdw_sim.visualization.inspection_route import InspectionRoute
    from fdw_sim.visualization.gripper_mount_test import StationaryArmGuard
    from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
    from fdw_sim.visualization.pipe_transfer import build_target
    from fdw_sim.visualization.robot_model_export import _usd_rigid_matrix
    from pxr import UsdShade

    from fdw_sim.visualization import multi_supply as supply, line_welding, multi_line as batch
    from axial_vision import AxialVision, decision
    from fdw_sim.visualization import line_supply as single
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'formed_auto'))
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from adaptive_control import Control, sc
    import runtime12 as rt, dispatch, flow
    from fdw_sim.visualization import parallel_fleet as traffic, parallel_line as line, parallel_metrics
    from fdw_sim.visualization.parallel_return import seek_reweld
    from fdw_sim.visualization import pipe_transfer as intake, sort_transfer as sort
    from fdw_sim.visualization.weld_clamps import build_clamps
    from fdw_sim.visualization.tool_change_evidence import require_clamp, evaluate_change, guard_tools
    from fdw_sim.visualization.production_line import (
        wrist_return, check_rest, verify_result)
    from fdw_sim.visualization.multi_motion import RACKS, build_outputs, plan_sort, plan_return, ReturnAudit

    route, feed = InspectionRoute(), supply.SupplyRoute()
    survey = json.loads(args.survey.read_text(encoding="utf-8"))
    ref=json.loads(args.reference.read_bytes())
    if args.plates!=12:raise ValueError("recovery study is for 12 plates")
    d=sc.build(ref)
    (args.output_dir/'dynamic.json').write_text(json.dumps(d,indent=1,ensure_ascii=False,allow_nan=False))
    controller=Control(ref,d,report)
    plan=rt.physical(d)
    fleet=rt.Fleet(survey,controller.route)
    report["fleet_plan"]=d["fleet"]
    windows=[(w['begin'],w['end']) for w in d['forming']]
    parts=[w['part_id'] for w in d['forming']]
    starts_load=sorted((s for s in plan if s['group']=='LOAD' and s['phase']=='APPROACH_OPEN'),key=lambda s:s['cycle'])
    jobs=[parts.index(s['part_id']) for s in starts_load]
    first={part:jobs.index(i) for i,part in enumerate(parts)}
    GAPS_MM={part:(22,0,65)[i%3] for i,part in enumerate(parts)}
    jig_idle=set()
    archived=report['archived']={}
    report['outfeed']='Automatic removal after verified terminal rack placement and robot withdrawal. No outfeed travel time.'
    group_end={(s['cycle'],s['group']):s['end'] for s in plan}
    report['sequence']=plan
    data = json.loads((args.output_dir/'bend.json').read_bytes())
    cfg,free,bend = data["config"],data["steps"][-1],data["summary"]
    from roll import gate
    gate(bend)
    mass=bend['mass_kg']
    shape=dict(mass=mass,radius=bend["fitted_od_mm"]*.0005)
    report.update(bend=bend,body_checks=[])
    report["survey"] = survey
    report["route"] = route.audit(survey)
    report["supply_route"] = feed.audit(survey)
    print("[LINE] Building cell and solving joint paths", flush=True)
    dt = 1/120
    tools = load_tool_configuration(ROOT / "fdw_sim/config/fanuc_tooling.yaml")
    source = get_isaac_assets_root().rstrip("/") + "/" + tools["tools"]["gripper"]["candidate_usd_subpath"]
    context = omni.usd.get_context()
    if not context.open_stage(source):
        raise RuntimeError("failed to open Robotiq asset")
    for _ in range(3):
        app.update()
    original = context.get_stage()
    setup = inspect_motion_prerequisites(original)
    meters = UsdGeom.GetStageMetersPerUnit(original)
    identifier = original.GetRootLayer().identifier
    up = str(UsdGeom.GetStageUpAxis(original))
    default = original.GetDefaultPrim().GetPath()
    if not context.new_stage():
        raise RuntimeError("could not create isolated stage")
    stage = context.get_stage()
    compose_gripper_experiment(stage, identifier, meters=meters, up_axis=up, default_prim_path=default)
    mount = mount_fanuc_gripper(stage, resolve_robot_usd_path(ROBOT_CATALOG["fanuc_crx10ia"]), setup)
    model = UsdMountedArmModel(stage, mount)
    scene = SceneBuilder(SceneConfig(root_prim_path="/World/Station"))
    scene.add_ground_plane(size=38., center=(0., -2., -.85))
    bench = scene.add_cell_workbench("Weld", position=(.79, .65, -.85), size=(1.8, 1.8, .8),
                                     color=(.047, .063, .080))
    scene.add_pipe_base_plate("Weld", (-.79, -.65, .85))

    fixtures = [build_experiment(stage, np.zeros(3), .25, with_cradle=False, block_path="/World/"+part)
                for part in parts]
    build_target(stage, bench, fixtures[0])
    material = UsdShade.Material.Get(stage, "/World/TestMaterial")
    mobile_seat, deck, cradle, show_carrier = trial.build_carrier(stage, material)
    seat_b, deck_b, cradle_b, show_b = traffic.build_second(stage, material)
    if math.dist(seat_b, mobile_seat) > 1e-6:
        raise ValueError("incompatible decks")
    one=single.build_infeed(stage,material,mobile_seat,fixtures[0],show_carrier)
    feeders=[dict(one,block_path=f['block_path']) for f in fixtures]
    for i,f in enumerate(fixtures):
        prim=stage.GetPrimAtPath(f["block_path"])
        if abs(meters-1)>1.e-7 or abs(f["kilograms_per_unit"]-1)>1.e-7:raise ValueError('non-SI asset')
        f.update(mass_kg=mass,wall_m=cfg['t']*.001)
        UsdPhysics.MassAPI(prim).GetMassAttr().Set(mass/f["kilograms_per_unit"])
        delta=shell.handoff(stage,f,cfg,free)
        start=np.asarray(feeders[0]["initial_fork_m"])+[0.,0.,f["initial_clearance_m"]]+delta
        if not i:
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*start)/meters)
            report.update(shell_start_m=start.tolist(),registration_delta_m=delta,mass_kg=mass,feeder=feeders[0],fixture=f)
            report['seam']=trace.configure_seam(stage,f)
        else:
            if trace.configure_seam(stage,f)!=report['seam']:raise ValueError('wrong section')
            UsdGeom.Imageable(prim).MakeInvisible()
            # Inactive until material is released. Separate storage at boot only.
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.,0.,10.+i))
    print('PAYLOAD',mass,report['seam'],flush=True)
    supply.mark_lane(stage, route.waypoints, root="/World/OutboundLane", color=(.92, .53, .08))
    clamps = build_clamps(stage, change.TARGET, material)
    drives = [UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(p), "linear").GetTargetPositionAttr()
              for p in clamps["joint_paths"]]
    station = build_inspection_bench(stage, PIPE_BASE_XYZ_M, material)
    target, base = np.array(station["seat_m"]), np.array(station["base_m"])
    outputs = build_outputs(stage, material, base)
    incoming = intake.plan_transfer(model, mobile_seat)
    initial = incoming["APPROACH_OPEN"][0]
    exchange, welding = change.plan(model), trace.plan(model)
    _, paths = trace.return_plan(model, mobile_seat, sort.SEAT, welding)
    q2_start = paths["UNLOAD_APPROACH"][0]
    park = wrist_return(paths["INSPECT_CLEAR"][-1], model.limits)
    mount2, pads2 = build_receiver(stage, identifier, default, setup,
        resolve_robot_usd_path(ROBOT_CATALOG["fanuc_crx10ia"]), q2_start, base)
    model2 = UsdMountedArmModel(stage, mount2)
    report['pad_material']=payload.fit_pads(stage, setup["pad_paths"]+pads2)
    print('PADS SURFACE',report['pad_material'],flush=True)
    jig = fixtures[0]["jig"]
    for fixture, feeder in zip(fixtures, feeders):
        fixture.update(support_path=jig["root_path"], support_paths=jig["support_paths"],
                       target_support_path=station["root_path"],
                       target_support_paths=(cradle["support_paths"]+station["support_paths"]+
                                             clamps["pad_paths"]+feeder["support_paths"]+
                                             [p for name in RACKS for p in outputs[name]["support_paths"]]+
                                             cradle_b["support_paths"]))
    for m in (mount, mount2):
        monitor_environment(stage, m, fixtures[0])
    fixtures[0].update(robot_roots=[m[k]+"/" for m in (mount, mount2)
                                   for k in ("robot_path", "gripper_root_path")],
                       robot_bases=[m["arm_base_path"]+"/" for m in (mount, mount2)])
    rack = build_rack(stage, change.GRIPPER, change.TORCH, mount["gripper_base_path"])
    locks = change.ToolLocks(stage, mount, model, rack)
    # The two approximate collision hulls extend past the coincident mating
    # planes. Keep the same flange/base pair exclusion as the mounted joint.
    interface_filter = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(mount["terminal_body_path"]))
    interface_filter.CreateFilteredPairsRel().AddTarget(mount["gripper_base_path"])
    report["mating_pair_exclusion"] = [mount["terminal_body_path"], mount["gripper_base_path"]]
    initialize_arm(stage, mount, model, initial)
    line_welding.clock_parked_torch(stage, model, locks)
    cell = FormingCell(stage,feeders[:1],fixtures[:1],args.output_dir)
    vision = AxialVision(stage, dict(zip(parts, fixtures)), dt, GAPS_MM, camera_path=station["camera_path"])
    report.update(fixtures=fixtures, dt_sec=dt, synthetic_gaps_mm=GAPS_MM, cycles=[], occupancy={},
                  stage_origin_m=PIPE_BASE_XYZ_M, station=station, deck=deck, cradle=cradle, cradle_b=cradle_b, deck_b=deck_b,
                  feeders=feeders, outputs=outputs, clamps=clamps, rack=rack,
                  mobile_seat_m=mobile_seat.tolist(), sequence=plan,
                  scope="successive identical solved sections, distinct free shells, prescribed single fork and AMRs, axial weld",
                  plasticity_solved=True, longitudinal_seam=True, rotation_commanded=False, wheel_physics_verified=False,
                  real_weld_quality_verified=False, physical_shipment_verified=False,
                  automatic_rework=True, max_repair_passes=1)
    import early_workshop
    report['background']=early_workshop.install(stage)
    print('[SHOP]',report['background'],flush=True)
    ticks = log.output.with_suffix(".ticks")
    ticks.mkdir()
    viewport = hud = None
    if not args.headless or args.record:
        from omni.kit.viewport.utility import get_active_viewport
        view = UsdGeom.Camera.Define(stage, "/World/LineCamera")
        view.CreateFocalLengthAttr(24.)
        view.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        op = view.AddTransformOp()

        def look(eye, aim):
            op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim),
                                          Gf.Vec3d(0, 0, 1)).GetInverse())

        look([-12., -7., 1.3], [-11., -5.2, -.05])
        viewport = get_active_viewport()
        viewport.camera_path = view.GetPath()
        if args.record:
            import carb
            carb.settings.get_settings().set("/app/viewport/grid/enabled",False)
            viewport.resolution=(1920,1080)
        if not args.headless:
            import omni.ui as ui
            window = ui.Window("FDW-OPS   |   Sheet forming and longitudinal seam", width=790, height=120)
            window.position_x, window.position_y = 48, 638
            with window.frame:
                with ui.VStack():
                    hud = ui.Label("TUBE_01", style={"font_size": 21})
                    detail = ui.Label("Ready", style={"font_size": 18})
    from fdw_sim.visualization.transfer_view import _finished_png
    if args.record:
        from omni.kit.viewport.utility import capture_viewport_to_file
        (args.output_dir/'frames').mkdir()
    images=(args.output_dir/'frames.csv').open('x',newline='',buffering=1)
    media=csv.writer(images,lineterminator='\n')
    media.writerow('index tick wall view phase cycle fault state sheet'.split())
    fc=0
    previous_view=[None]
    def take(kind,segment=None,fault='clean',state='RUN'):
        nonlocal fc
        if not args.record:return
        if tick:
            show_carrier(vehicles[0])
            show_b(vehicles[1])
            single.show_infeed(stage,measured[0])
        if not fc:
            view.GetFocalLengthAttr().Set(early_workshop.FOCAL_MM)
            look(early_workshop.EYE,early_workshop.AIM)
        for _ in range(7 if not fc else 2):app.update()
        path=args.output_dir/'frames'/f'{fc:05d}.png'
        capture_viewport_to_file(viewport,str(path))
        for _ in range(105):
            app.update()
            if _finished_png(path):break
            time.sleep(.004)
        if not _finished_png(path) or omni.timeline.get_timeline_interface().is_playing():
            raise RuntimeError('capture failure '+str(path))
        phase=segment['phase'] if segment else '+'.join(s['phase'] for s in active.values())
        media.writerow([fc,tick if tick else -3312+round(j*3312/220),stepper.steps if tick else 0,kind,phase,segment['cycle'] if segment else 0,fault,state,-1 if tick else j])
        fc+=1

    tick=0
    forming_samples=[]
    log.event('FORMING_STARTED',part=parts[0],tick=-3312)
    for j in range(221):
        u_form=j/220
        state=cell.update(u_form)
        forming_samples.append(dict(frame=j,seconds=cell.duration_s*u_form,sample=state))
        if j%24==0:print('FORMING',j,flush=True)
        if args.record:
            segment=dict(phase=state['phase'],cycle=0)
            if j%15==0 or j==220:take('wide',segment)
        elif not args.headless:
            look(*cell.camera(u_form))
            app.update()
            time.sleep(cell.duration_s/220)
    if omni.timeline.get_timeline_interface().is_playing():raise ValueError('clock advanced before handoff')
    runs=[dict(info=cell.info,samples=forming_samples,duration_s=cell.duration_s,
               body_paths=[fixtures[0]['block_path']],part_id=parts[0],begin=-3312,end=0)]
    report['forming']=dict(runs=runs,mode='one shared tool, identical plates, same quasi-static section solution',
                         duration_s=cell.duration_s,body_paths=[f['block_path'] for f in fixtures])
    log.event('FORMING_FINISHED',part=parts[0],tick=0)
    released=[0]+[None]*(len(parts)-1)
    def store_forming():
        (args.output_dir/'forming.json').write_text(json.dumps(report['forming'],indent=2,allow_nan=False,default=lambda v:v.tolist()))
    store_forming()

    report["solver_counts"]=payload.precision(stage,mount,mount2,fixtures[0])
    scene_path = "/World/GripperPhysicsScene"
    world = World(stage_units_in_meters=meters, physics_dt=dt, rendering_dt=dt, physics_prim_path=scene_path)
    world.get_physics_context().set_gravity(-9.81)
    world.reset()
    world.pause()
    interface = omni.physx.get_physx_simulation_interface()

    def attach():
        world.pause()
        app.update()
        attachment = ensure_physx_attachment(interface, context.get_stage_id())
        omni.physx.get_physx_interface().set_simulation_layer(stage.GetRootLayer().identifier)
        return attachment

    art, names, binding = bind_live_gripper(context.get_stage, world, NativeGripperArticulation,
        omni.physics.tensors.create_simulation_view, physics_scene_path=scene_path,
        prepare_attachment=attach, articulation_path=mount["gripper_root_path"])
    stage.SetEditTarget(stage.GetRootLayer())
    report["binding"] = binding
    index = binding["commanded_joint_index"]
    arm = art._simulation_view.create_articulation_view(mount["arm_articulation_path"])
    if arm.count != 1 or list(arm.shared_metatype.dof_names) != list(model.names):
        raise RuntimeError("expected a separate six-axis FANUC articulation")
    if not np.max(np.abs(arm.get_dof_positions()[0]-initial)) < .01:
        raise RuntimeError("initial arm pose mismatch")
    report["drives"] = payload.drive(art,index)
    servo = PrimaryPositionServo(lambda: art.get_joint_positions()[index],
                                 lambda q: art.set_primary_target(q, index), setup["limit_rad"], dt)
    receiver = NativeGripperArticulation(prim_path=mount2["arm_articulation_path"])
    receiver.initialize(physics_sim_view=art._simulation_view)
    guard = StationaryArmGuard(receiver._view)
    idx = receiver.dof_names.index("finger_joint")
    report["receiver_drives"] = payload.drive(receiver,idx)
    servo2 = PrimaryPositionServo(lambda: receiver.get_joint_positions()[idx],
                                  lambda q: receiver.set_primary_target(q, idx), setup["limit_rad"], dt)
    carrier = art._simulation_view.create_rigid_body_view("/World/Carrier")
    if carrier.count != 1 or np.max(abs(guard.start-q2_start)) > .01:
        raise ValueError("missing mobile carrier or receiver start mismatch")
    body = art._simulation_view.create_rigid_body_view
    carrier_b = body(traffic.ROOT_B)
    if carrier_b.count != 1:
        raise ValueError("missing inbound carrier")
    forks = [body(one["body_path"])]
    if any(f.count != 1 for f in forks):
        raise RuntimeError("missing feed forks")
    pipes = [body(f["block_path"]) for f in fixtures]
    for pipe in pipes[1:]:flow.simulation(pipe,True)
    for pipe, fixture in zip(pipes, fixtures):
        if pipe.count != 1 or not math.isclose(float(pipe.get_masses().flat[0])*fixture["kilograms_per_unit"],
                                                 mass, rel_tol=1e-4):
            raise ValueError("live pipe mass or body count mismatch")
    torch = art._simulation_view.create_rigid_body_view(rack["torch_path"])
    if torch.count != 1 or not math.isclose(float(torch.get_masses().flat[0])*fixture["kilograms_per_unit"],
                                            rack["torch_mass_kg"], rel_tol=1e-4):
        raise ValueError("live torch mass or body count mismatch")
    gravity = UsdPhysics.Scene.Get(stage, scene_path).GetGravityMagnitudeAttr().Get()
    if not math.isclose(gravity*meters, 9.81, abs_tol=.001):
        raise RuntimeError("unexpected gravity")
    contacts = [ContactEvidence(f, setup["pad_paths"], context.get_stage_id(), dt,
                                PhysicsSchemaTools.intToSdfPath, ContactEventType.CONTACT_LOST) for f in fixtures]
    dock = change.RackContacts(rack, contacts[0])
    owners = {f["block_path"]: c for f, c in zip(fixtures, contacts)}

    def receive(headers, data):
        try:
            for h in headers:
                a, b = (str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0, h.collider1))
                observers = [owners[p] for p in (a, b) if p in owners]
                for observer in observers or (dock,):
                    observer.callback([h], data)
        except Exception as exc:
            contacts[0].error = str(exc)

    subscription = interface.subscribe_contact_report_events(receive)
    if subscription is None:
        raise RuntimeError("contact subscription unavailable")
    stepper = ManualPhysxStepper(interface,
        lambda: omni.physx.get_physx_interface().update_transformations(False, True),
        lambda: None,
        omni.timeline.get_timeline_interface().is_playing, stage_id=context.get_stage_id(), dt=dt)
    dt_steps = 5
    desired, desired2 = initial, q2_start
    open_rad = math.radians(4.)
    indices = np.array([0], np.int32)
    cycles = report["cycles"]
    for n, j in enumerate(jobs):
        cycles.append(dict(part_id=parts[j], attempt=starts_load[n]['attempt'], pipe_path=fixtures[j]["block_path"]))
    occupancy = report["occupancy"]
    current_a = feed.sample("INFEED_SETTLE", 0.)
    group_rows, group_starts = {}, {}
    active = {}
    verdict = ""
    approaches, deliveries, sorts, audits, moves = {}, {}, {}, {}, {}
    history = []
    count_done = 0

    def drive(view, pose):
        x, y, yaw = pose
        xyz = np.array([x-PIPE_BASE_XYZ_M[0], y-PIPE_BASE_XYZ_M[1], mobile_seat[2]])
        goal = [*(xyz/meters), 0., 0., math.sin(yaw/2), math.cos(yaw/2)]
        view.set_kinematic_targets(np.array([goal], np.float32), indices)

    def save_phase(number, data):
        if len(data) != plan[number]["end"]-plan[number]["begin"]:
            raise ValueError("incomplete phase")
        with gzip.open(ticks/f"{number:04d}.jsonl.gz", "xt", compresslevel=1) as stream:
            for r in data:
                stream.write(json.dumps(r, allow_nan=False, separators=(",", ":"))+"\n")

    def select(n, scan):
        nonlocal verdict
        cycle = cycles[n-1]
        part = cycle["part_id"]
        if scan["pipe_path"] != cycle["pipe_path"] or scan["attempt"] != cycle["attempt"]:
            raise ValueError("optical part or attempt mismatch")
        cycle.update(scan=scan, calibration=vision.calibration, scan_step=tick, scan_physics_step=stepper.steps)
        order = cycle["decision"] = decision(scan, part)
        controller.observe(order,scan['gap_mm'],tick)
        name = cycle["slot"] = batch.slot_for(order, part, occupancy)
        verdict = f"{part}  {order['verdict']}  {order['score']:.3f}  ->  {name}"
        print("[LINE]", verdict, flush=True)
        log.event("RACK_SELECTED", cycle=n, slot=name, **order)
        sorting = sorts[n] = plan_sort(model, name)
        if np.max(abs(sorting["APPROACH_OPEN"][0]-desired2)) > 1.e-4:
            raise ValueError("discontinuous sorting approach")
        audits[n] = FeedingAudit(dt, sort.SEAT, RACKS[name], sort.TRAVEL_Z, base, name, **shape)

    def draw(s, tick):
        group, phase, n = s["group"], s["phase"], s["cycle"]
        i = jobs[n-1]
        center = poses[i][:3, 3]
        vehicle = vehicles[int(group == "INDEX" or s["carrier"] == "B")][:3, 3]
        t = (tick-group_starts[n, group])*dt
        u = (tick-s["begin"])/(s["end"]-s["begin"])
        if group in ("INDEX", "SUPPLY"):
            look(*supply.camera(phase, u, center, vehicle))
        elif group == "LOAD":
            look(*intake.camera_view(mobile_seat, t))
        elif group == "COUPLE":
            look(*change.camera_view(t))
        elif group == "TRACE":
            look(*trace.camera_view(t))
        elif group == "RELEASE":
            look(*change.camera_view(0.))
        elif group in ("CLEAR", "VISION"):
            look(target+[-.47, -1.22, .57], target+[0., .20, .15])
        elif group == "BACK":
            look(*trial.camera("TRANSPORT", u, center, obs["flange_m"], vehicle))
        elif group == "RESET":
            look(base+[-1.76, 1.7, 1.05], base+[-.04, .46, .28])
        elif group in ("SORT", "RELOAD"):
            if group == "RELOAD" or cycles[n-1]["slot"] == "REWELD":
                look(center+[-.56, -.98, .61], center+[0., 0., .07])
            else:
                look(*(base+trial.TURN @ p for p in sort.camera(phase, u, trial.TURN.T @ (center-base))))
        else:
            look(*trial.camera(phase, u, center, obs["flange_m"], vehicle))
        app.update()

    gate_file=(args.output_dir/'gates.jsonl').open('x',buffering=1)
    guards={}
    results=[]
    def admission(tick,s,row,number):
        local_time=tick-s['end']
        if local_time == -30:guards[number]=Barrier(s,args.policy,args.clean)
        barrier=guards[number]
        n=s['cycle']
        item=jobs[n-1]
        sample=row
        q0,q1=q,q2
        elapsed=0
        while True:
            event=barrier.sample(local_time,sample,report,stepper.steps,q0.tolist(),q1.tolist(),
                                 desired.tolist(),desired2.tolist(),s['phase']=='WELD')
            gate_file.write(json.dumps(event,allow_nan=False,default=lambda x:x.tolist())+'\n')
            if local_time<0:return
            if not elapsed:
                print('BOUNDARY',tick,stepper.steps,barrier.key,barrier.fault,event['state'],flush=True)
            if event['state']=='STOP':
                raise RuntimeError('revalidation deadline '+barrier.key)
            if event['state']=='GO':
                results.append(dict(key=barrier.key,scheduled=tick,actual=stepper.steps,
                               held=elapsed,fault=barrier.fault,proof=event['proof']))
                if elapsed:print('RESUME',tick,stepper.steps,elapsed,flush=True)
                return
            if len(active)>1:
                raise RuntimeError('hold conflicts with concurrent work, stop before next motion')
            if elapsed in (0,84,168):take('wide',None,barrier.fault,'HOLD')

            # Hold only at stationary handoffs. No teleporting the pipe or moving clocks backwards.
            drive(carrier,current_a)
            drive(carrier_b,fleet.sample_b(tick*dt))
            arm.set_dof_position_targets(np.array([desired],np.float32),indices)
            guard.hold(desired2)
            servo.command(payload.target(jaw))
            servo2.command(payload.target(jaw2))
            dock.begin_step()
            for observer in contacts[1:]:observer.begin_step()
            stepper.step()
            elapsed+=1
            local_time+=1
            q0=np.array(arm.get_dof_positions()[0],float)
            q1=receiver.get_joint_positions()[guard.indices]
            if not max(np.max(abs(q0-desired)),np.max(abs(q1-desired2)))<.03:
                raise RuntimeError('hold drift')
            item_pose=trace.body_pose(pipes[item].get_transforms()[0],meters)
            ob=locks.observe(model,q0)
            load=contacts[item]
            f=load.read()
            rails=list(load.support_forces.values())
            sel=mount2 if line.receiver(s['group'],s['phase']) else mount
            tp=_usd_rigid_matrix(UsdGeom.XformCache(),stage.GetPrimAtPath(sel['tcp_candidate_path']),meters)
            car=None
            if condition(s)=='cradle':
                view=carrier_b if s['carrier']=='B' else carrier
                pose=trace.body_pose(view.get_transforms()[0],meters)
                car=[*pose[:3,3].tolist(),math.atan2(pose[1,0],pose[0,0])]
            channels=hold_channels(s,rails,RACKS,car,cycles[n-1].get('slot'))
            sample=dict(center_m=item_pose[:3,3].tolist(),axis=item_pose[:3,1].tolist(),
                        pads_n=[f['left'],f['right']],tcp_m=tp[:3,3].tolist(),**channels)
            sample.update(ob)
            if load.unexpected_force_n>.01:raise ValueError('unexpected contact during hold')

    started = time.monotonic()
    with gzip.open(log.output.with_suffix(".world.gz"), "xt", compresslevel=1) as world_log:
        for tick in range(1, max(s["end"] for s in plan)+1):
            if not app.is_running():
                raise RuntimeError("viewer closed before test completed")
            controller.authorize(tick-1,log)
            for number in controller.segments(tick-1,plan):
                s = active[number] = plan[number]
                group, phase, n = s["group"], s["phase"], s["cycle"]
                cycle = cycles[n-1]
                key = n, group
                if key not in group_rows:
                    group_starts[key] = tick-1
                    group_rows[key] = []
                log.event("PHASE_STARTED", number=number, **s)
                print("[LINE]", tick-1, n, s["part_id"], group, phase, flush=True)
                if flow.empty(s):
                    continue
                if group == "LOAD" and phase == "APPROACH_OPEN":
                    if cycle['attempt']==2 and not cycles[first[s['part_id']]].get("rework_pickup"):
                        raise ValueError("no authorized repair transfer")
                    approaches[n] = FeedingAudit(dt, mobile_seat, intake.TARGET, intake.TRAVEL_Z, **shape)
                    deliveries[n] = InspectionEvidence(dt, trace.TARGET, target, mass)
                if phase in ("CLAMP_CLOSE","CLAMP_HOLD","CLEAR_RACK"):
                    alignment=trace.alignment(trace.body_pose(pipes[jobs[n-1]].get_transforms()[0],meters))
                    cycle.setdefault('alignment',{})[phase]=alignment
                    print('ALIGN',phase,alignment["grip_roll_deg"],flush=True)
                if group == "TRACE" and phase == "CLEAR_RACK":
                    prior = cycles[first[s['part_id']]]["decision"] if cycle['attempt']==2 else None
                    original=trace.body_pose(pipes[jobs[n-1]].get_transforms()[0],meters)
                    cycle['seam_registration']=original.tolist()
                    welding=trace.plan(model,original)
                    weld = evidence_axial.Pass(vision.start(s["part_id"], repair=prior),dt)
                    cycle["weld_samples"] = weld.rows
                if group == "RESET":
                    if phase == "SEEK_REWELD":
                        raise ValueError('delayed retrieval requires a separate motion audit')
                    elif phase == "EMPTY_TO_SEAT":
                        for p, _, fn in plan_return(model, sorts[n], paths, rework=False):
                            moves[n, p] = fn
                if group == "RELOAD":
                    if phase == "WRIST_RESTORE":
                        reload_audit = ReturnAudit(dt, base, mobile_seat)
                        reload_audit.evidence=InspectionEvidence(dt,RACKS["REWELD"],mobile_seat,mass)
                        for p, _, fn in plan_return(model, sorts[n], paths, rework=True):
                            moves[n, p] = fn
                    reload_audit.before(phase)
                if group == "COUPLE" and phase in change.SWITCH:
                    locks.switch(phase, group_rows[key], dt)
                if group == "RETURN" and phase in ("RELEASE_TORCH", "LOCK_GRIPPER"):
                    trial.switch(locks, phase, group_rows[key], dt)
                if group == "DELIVER":
                    jig_idle.discard(s['part_id'])
                    evidence = deliveries[n]
                    if phase.endswith("_LIFT"):
                        evidence.require_pick()
                    if phase.endswith("_OPEN"):
                        evidence.require_release()
                    if phase == "TRANSPORT":
                        evidence.require_departure()
                if group in ("LOAD", "SORT"):
                    (approaches if group == "LOAD" else audits)[n].before(phase)

            current_a = fleet.tracks['A'][tick]
            drive(carrier, current_a)
            drive(carrier_b, fleet.sample_b(tick*dt))
            assigned = {}
            jaw = jaw2 = open_rad
            for number, s in active.items():
                if s["group"]=="INDEX":
                    item=parts.index(s['part_id'])
                    if released[item] is not None:raise ValueError("index must precede material release")
                    up=rt.index(mobile_seat,(tick-s['begin'])/(s['end']-s['begin']))
                    forks[0].set_kinematic_targets(np.array([[*(up/meters),0.,0.,0.,1.]],np.float32),indices)
                if flow.empty(s):
                    continue
                group, phase, n = s["group"], s["phase"], s["cycle"]
                item = jobs[n-1]
                if item in assigned:
                    raise ValueError("overlapping operations on one part")
                assigned[item] = number
                u = min(1.,(tick-s["begin"])/(s.get('motion_end',s["end"])-s["begin"]))
                contacts[item].pads = pads2 if line.receiver(group, phase) else setup["pad_paths"]
                if group == "SUPPLY":
                    single.command_infeed(forks[0],mobile_seat,phase,u,meters)
                elif group == "LOAD":
                    desired, jaw = intake.command(incoming, phase, u)
                elif group == "COUPLE":
                    desired, fraction = change.command(exchange, phase, u)
                elif group == "TRACE":
                    desired, spin, _, axial_y = trace.command(welding, phase, (tick-s["begin"])*dt)
                elif group == "RETURN" or group == "DELIVER" and phase != "TRANSPORT":
                    if line.receiver(group, phase):
                        desired2, jaw2 = trial.command(paths, phase, u, desired2)
                    else:
                        desired, jaw = trial.command(paths, phase, u, desired)
                elif group == "CLEAR":
                    origin = paths["INSPECT_CLEAR"][-1]
                    desired2 = origin+(park-origin)*intake.smooth(u/.93)
                elif group == "SORT":
                    duration = (s["end"]-s["begin"])*dt
                    ramp = min(1., u*duration/sort.DURATIONS[phase]) if phase == "CLOSE_CONTACT" else u
                    desired2, jaw2 = intake.command(sorts[n], phase, ramp)
                elif group in ("RESET", "RELOAD"):
                    desired2, jaw2 = moves[n, phase](u)
                if phase in ("CLAMP_CLOSE", "UNCLAMP"):
                    if phase == "UNCLAMP":
                        fraction = 1.-intake.smooth(u/.72)
                    for drive_attr in drives:
                        if not drive_attr.Set(fraction*clamps["nominal_command_m"]/meters):
                            raise RuntimeError("clamp command failed")
            arm.set_dof_position_targets(np.array([desired], np.float32), indices)
            guard.hold(desired2)
            servo.command(payload.target(jaw))
            servo2.command(payload.target(jaw2))
            dock.begin_step()
            for other in contacts[1:]:
                other.begin_step()
            stepper.step()
            q = np.array(arm.get_dof_positions()[0], float)
            q2 = receiver.get_joint_positions()[guard.indices]
            for actual, goal in ((q, desired), (q2, desired2)):
                if (np.any(actual < model.limits[:, 0]-.001) or np.any(actual > model.limits[:, 1]+.001)
                        or not np.max(np.abs(goal-actual)) < .03):
                    raise RuntimeError(f"arm feedback mismatch {actual} vs {goal}")
            vehicles = [trace.body_pose(v.get_transforms()[0], meters) for v in (carrier, carrier_b)]
            fleet.check(tick*dt, *vehicles, current_a, mobile_seat)
            positions = [[*m[:3, 3].tolist(), math.atan2(m[1, 0], m[0, 0])] for m in vehicles]
            poses = [trace.body_pose(pipe.get_transforms()[0],meters) if released[i] is not None and parts[i] not in archived
                     else None for i,pipe in enumerate(pipes)]
            measured = [f.get_transforms()[0, :3].astype(float)*meters for f in forks]
            coupler = any(s["group"] == "COUPLE" for s in active.values())
            obs = locks.observe(model, q, clamps if coupler else None)
            cache = UsdGeom.XformCache()
            feedback = dict(step=tick, tubes={}, forks_m=[f.tolist() for f in measured],
                            carriers=positions, q_rad=q.tolist(), receiver_rad=q2.tolist())
            sensor = None
            for item, observer in enumerate(contacts):
                part = parts[item]
                if part in archived:
                    if item in assigned:raise ValueError("reuse after outfeed")
                    feedback["tubes"][part]=dict(kind='archived',slot=archived[part])
                    continue
                if released[item] is None:
                    if item in assigned or (tick%120==1 and not pipes[item].get_disable_simulations()[0,0]):
                        raise ValueError("use of unreleased stock")
                    feedback["tubes"][part]=dict(kind="pending")
                    continue
                f = observer.read()
                loads = list(observer.support_forces.values())
                pads = [f["left"], f["right"]]
                pos, axis = poses[item][:3, 3], poses[item][:3, 1]
                tube = feedback["tubes"][part] = dict(center_m=pos.tolist(), axis=axis.tolist(),
                                                      pads_n=pads, slot=None, support_n=[], kind="active")
                if item not in assigned:
                    slot = next((k for k, v in occupancy.items() if v == part), None)
                    if part in jig_idle:
                        offset=0
                        supply.check_waiting(pos,axis,loads[:4],trace.TARGET,tick)
                    elif slot is None:
                        offset = 16
                        supply.check_waiting(pos, axis, loads[16:20], measured[0], tick-released[item])
                    else:
                        offset = 20+4*list(RACKS).index(slot)
                        batch.check_parked(pos, axis, pads, loads[offset:offset+4], outputs[slot]["center_stage_m"])
                    if max(pads+loads[:offset]+loads[offset+4:]) > .01:
                        raise ValueError(f"stray contact on idle part {part}")
                    tube.update(slot=slot,support_n=loads[offset:offset+4],kind="parked" if slot else "jig" if part in jig_idle else "waiting")
                    continue
                number = assigned[item]
                s = plan[number]
                group, phase, n = s["group"], s["phase"], s["cycle"]
                cycle = cycles[n-1]
                rows = group_rows[n, group]
                vehicle = int(s["carrier"] == "B")
                rails = loads[:-4]
                wrong = loads[-4:]
                if vehicle:
                    rails[4:8], wrong = wrong, rails[4:8]
                if max(wrong) > .01:
                    raise ValueError("tube on wrong vehicle")
                second = line.receiver(group, phase)
                flange = mount2 if second else mount
                tcp = _usd_rigid_matrix(cache, stage.GetPrimAtPath(flange["tcp_candidate_path"]), meters)
                row = dict(group=group, phase=phase, time_s=tick*dt, center_m=tube["center_m"],
                           axis=tube["axis"], tcp_m=tcp[:3, 3].tolist(), q_rad=feedback["q_rad"],
                           receiver_rad=feedback["receiver_rad"], cradle_m=positions[vehicle][:3],
                           yaw_rad=positions[vehicle][3], pads_n=pads, source_n=rails[:4], cradle_n=rails[4:8],
                           target_n=rails[8:12], clamp_n=rails[12:16], infeed_n=rails[16:20],
                           rack_n={name: rails[20+4*j:24+4*j] for j, name in enumerate(RACKS)},
                           other_n=observer.unexpected_force_n, other_cradle_n=wrong)
                row.update(body_pose=poses[item].tolist(),wall_step=stepper.steps)
                if phase in ('CLOSE_CONTACT','PICK_CLOSE','UNLOAD_CLOSE','LIFT','LOWER','PICK_LIFT','UNLOAD_LIFT','AMR_LOWER','INSPECT_LOWER') and (tick%120==0 or tick==s['end']):
                    print("JAW",np.round(np.degrees(receiver.get_joint_positions()[idx:] if second else art.get_joint_positions()),3),flush=True)
                    print("PADS",phase,tick,np.round(pads,2), np.round(pos,5), np.round(tcp[:3,3]-pos,5), 'seats',np.round([sum(rails[j:j+4]) for j in (0,4,8,12,20)],1),flush=True)
                rows.append(row)
                if group in ("COUPLE", "RETURN", "TRACE", "RELEASE"):
                    row.update(jig_n=rails[:4], seat_gaps_m=dock.gaps, **obs)
                    if max(pads+rails[4:12]+rails[16:]) > .01:
                        raise RuntimeError("unexpected contact at weld fixture")
                    history.append(row)
                    if len(history) > 120:
                        del history[0]
                    if group == "COUPLE":
                        guard_tools(row)
                    elif group == "TRACE":
                        trial.check_seats(row)
                        weld.update(phase, spin, axial_y, model, q, locks, pipes[item], torch,row)
                    else:
                        trial.check_locks(row)
                    if group in ("TRACE", "RETURN") and (tick-s["begin"]-1) % 12 == 0:
                        require_clamp(history, trace.TARGET, dt)
                elif group in ("LOAD", "SORT", "RELOAD", "DELIVER", "RESET", "CLEAR"):
                    if second or group == "LOAD" or phase != "TRANSPORT":
                        predicted = (model2.predict(q2) if second else model.predict(q))[1]
                        if not math.dist(predicted[:3, 3], row["tcp_m"]) < .002:
                            raise RuntimeError("gripper TCP feedback mismatch")
                if group == "SUPPLY":
                    u = (tick-s["begin"])/(s["end"]-s["begin"])
                    rt.check_fork(measured[0],single.fork_center(mobile_seat,phase,u))
                    row["infeed_m"] = measured[0].tolist()
                    if max(rails[:4]+rails[8:16]+rails[20:]) > .01:
                        raise RuntimeError("foreign support during supply")
                elif group == "RELOAD":
                    reload_audit.update(row)
                elif phase == "BACK_LOADED":
                    drift = batch.back_loaded(row)
                    cycle["max_rework_drift_m"] = max(cycle.get("max_rework_drift_m", 0.), drift)
                elif group == "RESET":
                    name = cycle["slot"]
                    batch.check_parked(pos, axis, pads, row["rack_n"][name], outputs[name]["center_stage_m"])
                    if max(rails[:20]+[sum(v) for k, v in row["rack_n"].items() if k != name]) > .01:
                        raise ValueError("wrong rack")
                elif group in ("LOAD", "SORT"):
                    (approaches if group == "LOAD" else audits)[n].update(row)
                elif group == "DELIVER":
                    if max(rails[12:]) > .01:
                        raise RuntimeError("unplanned support during inspection delivery")
                    deliveries[n].update(row)
                elif group in ("CLEAR", "VISION"):
                    check_rest(row, target, "target_n")
                    if max(rails[:8]+rails[12:]) > .01:
                        raise ValueError("unplanned support during scan")
                    if group == "VISION":
                        sensor = n, item, tick-s["begin"]
            if not any(s["group"] in ("COUPLE", "TRACE", "RETURN", "RELEASE") for s in active.values()):
                trial.check_locks(dict(phase="IDLE", seat_gaps_m=dock.gaps, **obs))
            for entry in active.values():
                if entry["group"]=="INDEX":
                    rt.check_fork(measured[0],up)
            controller.verify(tick,log,feedback,fleet,survey)
            blank=controller.forming(tick,parts,log)
            if blank:
                i,j=blank
                a,b=controller.windows[i]
                if math.dist(measured[0],feeders[0]['initial_fork_m'])>1.e-5:
                    raise ValueError('incorrect empty fork alignment')
                if not j:
                    log.event('FORMING_STARTED',part=parts[i],tick=tick)
                    cell.next_plate(stage,fixtures[i],pipes[i])
                    forming_samples=[]
                    runs.append(dict(info=cell.info,samples=forming_samples,duration_s=cell.duration_s,
                                     body_paths=[fixtures[i]['block_path']],part_id=parts[i],begin=a,end=b))
                u_form=j/220
                state=cell.update(u_form,pipes[i])
                forming_samples.append(dict(frame=j,seconds=cell.duration_s*u_form,sample=state,tick=tick))
                feedback['forming']=dict(part_id=parts[i],frame=j,phase=state['phase'])
                if j==220:
                    released[i]=tick
                    log.event("FORMING_FINISHED",part=parts[i],tick=tick)
                    print("RELEASED",parts[i],tick,cell.info['continuity'],flush=True)
                    store_forming()
            world_log.write(json.dumps(feedback, allow_nan=False, separators=(",", ":"))+"\n")
            if viewport and not args.record and tick % dt_steps == 0:
                show_carrier(vehicles[0])
                show_b(vehicles[1])
                single.show_infeed(stage,measured[0])
                if hud is not None:
                    hud.text = f"{tick*dt:6.1f}s    " + "    ".join(
                        s["part_id"][-2:]+" "+s["phase"] for s in active.values() if not flow.empty(s))
                    detail.text = verdict or "A   process transfer    |    B   material supply"
            if sensor:
                n, item, rel = sensor
                scan = vision.scan_tick(app, poses[item], parts[item], log.output.with_suffix(".rgb")/f"{n:02d}", rel)
                if scan is not None:
                    select(n, scan)
            if viewport and not args.record and tick % dt_steps == 0:
                def priority(s):
                    if flow.empty(s):
                        return -1
                    if s["phase"] == "WELD":
                        return 10
                    return {"RELOAD": 9, "SORT": 8, "LOAD": 7, "DELIVER": 6, "TRACE": 5,
                            "COUPLE": 4, "RETURN": 4, "SUPPLY": 3, "VISION": 2}.get(s["group"], 1)
                draw(max(active.values(), key=priority), tick)
            for num,seg in active.items():
                if condition(seg) and tick>=seg['end']-30:
                    admission(tick,seg,group_rows[seg['cycle'],seg['group']][-1],num)
            controller.detect(tick,log,feedback,fleet,survey)
            if args.record:
                travel=any(s['group']=='BACK' or s['phase'] in ('TRANSPORT','SUPPLY_TRANSPORT','WELD') for s in active.values())
                keyframe=any(tick==s['end'] and s['phase'] in ('RGB_SCAN','RETRACT_OPEN','LIFT','PICK_LIFT','UNLOAD_LIFT','WELD','AMR_CLEAR','SUPPLY_DOCK','BACK_LOADED') for s in active.values())
                if tick%(240 if travel else 360)==0 or keyframe or (controller.block and tick%120==0) or any(tick in (f['begin'],f['begin']+sc.UPDATE,f['end']) for f in d['faults']) or tick in controller.by_tick or tick==d['end'] or (blank and blank[1]%30==0):
                    take('wide')
            if not args.headless:
                time.sleep(max(0., started+tick*dt-time.monotonic()))
            for number, s in list(active.items()):
                if tick != s["end"]:
                    continue
                group, phase, n = s["group"], s["phase"], s["cycle"]
                cycle = cycles[n-1]
                part = cycle["part_id"]
                item = jobs[n-1]
                rows = group_rows[n, group]
                last = None
                if not flow.empty(s):
                    save_phase(number, rows[-(tick-s["begin"]):])
                    last = rows[-1]
                    report["body_checks"].append(dict(payload.verify_shell(stage,fixtures[item],pipes[item],meters,phase,stepper.steps),group=group,cycle=n))
                if group == "SUPPLY":
                    cycle["supply"] = feed.check(rows, mobile_seat, dt)
                    if cycle["supply"]["min_combined_mean_n"] < .8*mass*9.81:raise ValueError("insufficient payload support")
                elif group == "LOAD" and phase == "RETRACT_OPEN":
                    cycle["loading"] = approaches[n].finish()
                elif group == "COUPLE" and phase == "VERIFY_TORCH":
                    cycle["coupling"] = verify_result(evaluate_change(rows, change.TARGET, dt))
                elif group == "TRACE" and phase == "RETRACT":
                    cycle["welding"] = weld.finish()
                    print('AXIAL',part,cycle['welding'],flush=True)
                    (args.output_dir/f'pass_{n}.json').write_text(json.dumps(dict(part=part,attempt=cycle['attempt'],result=cycle['welding'],samples=cycle['weld_samples']),allow_nan=False))
                elif group == "RELEASE":
                    jig_idle.add(part)
                    for r in rows[-12:]:
                        check_rest(r, trace.TARGET, "source_n")
                        if max(r["clamp_n"]) > .01:
                            raise ValueError("clamps not open")
                elif group == "DELIVER" and phase == "INSPECT_CLEAR":
                    cycle["delivery"] = verify_result(deliveries[n].result())
                elif group == "SORT" and phase == "RETRACT_OPEN":
                    cycle["sorting"] = audits[n].finish()
                    name = cycle["slot"]
                    batch.check_parked(last["center_m"], last["axis"], last["pads_n"], last["rack_n"][name],
                                       outputs[name]["center_stage_m"])
                    occupancy[name] = part
                    log.event("RACK_CONFIRMED", part_id=part, slot=name, occupancy=occupancy)
                elif (group, phase) in (("RESET", "EMPTY_TO_DOCK"), ("RELOAD", "AMR_CLEAR")):
                    if max(abs(desired2-q2_start)) > .001:
                        raise ValueError("receiver not clear of AMR")
                    if group == "RELOAD":
                        cycle["rework_pickup"] = reload_audit.finish()
                        if occupancy.pop("REWELD") != part:
                            raise ValueError("lost identity at rework pickup")
                    elif cycle['slot']!='REWELD':
                        slot=cycle['slot']
                        if occupancy.pop(slot)!=part or part in archived:raise ValueError('outfeed mismatch')
                        archived[part]=slot
                        flow.simulation(pipes[item],True)
                        UsdGeom.Imageable(stage.GetPrimAtPath(fixtures[item]['block_path'])).MakeInvisible()
                        log.event("OUTFEED",part_id=part,slot=slot,tick=tick)
                if group_end[n,group]==tick:
                    del group_rows[n,group]
                log.event("PHASE_DONE", number=number, **s, last=last)
                del active[number]
                count_done += 1
    world.pause()
    if count_done != len(plan) or active:
        raise ValueError("incomplete production schedule")
    report["sequence"] = plan
    report["physics"] = stepper.diagnostics()
    report["fleet"] = fleet.summary()
    report['summary']=controller.finish(cycles,occupancy,archived)
    gate_file.close()
    images.close()
    if len(results)!=sum(bool(condition(s)) for s in plan) or stepper.steps!=tick+sum(z['held'] for z in results):
        raise RuntimeError('incomplete handoffs')
    plant=dict(policy=args.policy,nominal_ticks=tick,physics_ticks=stepper.steps,frames=fc,
               held=sum(z['held'] for z in results),gates=results,nominal_seconds=tick*dt,actual_seconds=stepper.steps*dt,
               forming_seconds=cell.duration_s,total_s=cell.duration_s+stepper.steps*dt,
               finished_per_h=report['summary']['completed']*3600/(cell.duration_s+stepper.steps*dt),
               accepted_per_h=report['summary']['passed']*3600/(cell.duration_s+stepper.steps*dt))
    report['revalidation']=plant
    (args.output_dir/'plant.json').write_text(json.dumps(plant,indent=2))
    vision.close()
    report["status"] = "PASSED_SIMULATED_FORMED_ADAPTIVE"
    if hud is not None:
        hud.text = f"{len(parts)} SHEETS    |    {len(cycles)} SCANS    |    {len(cycles)-len(parts)} REPAIRS"
        detail.text = "   ·   ".join(k+" "+v[-2:] for k, v in occupancy.items())
        end = time.monotonic()+7.
        while app.is_running() and time.monotonic() < end:
            app.update()


def main():
    import os
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    p.add_argument("--policy",choices=("LIVE","P"),default="LIVE")
    p.add_argument("--clean",action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--plates", type=int,default=12)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--survey", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    args = p.parse_args()
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="formed_adaptive")
    from isaacsim import SimulationApp
    options = ["--/app/useFabricSceneDelegate=false"]
    root = os.environ.get("ISAAC_NUCLEUS_DIR")
    if root and Path(root).is_dir():
        options.append("--/persistent/isaac/asset_root/default="+root)
    app = SimulationApp({"headless": args.headless, "extra_args": options, "anti_aliasing": 0,
                         "renderer": "PathTracing", "samples_per_pixel_per_frame": 1,
                         "max_bounces": 3, "denoiser": True,
                         "disable_viewport_updates": args.headless and not args.record,"width":1280,"height":720})
    report = dict(status="FAILED", errors=[])
    code = 2
    try:
        try:
            run(app, args, log, report)
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = "FAILED"
            report["errors"].append(f"{type(exc).__name__}: {exc}")
            log.exception("production line", exc)
        log.save(report)
        print("[LINE] saved:", log.output, flush=True)
        print("[LINE]", report["status"], report["errors"], flush=True)
        if report["status"]=="PASSED_SIMULATED_FORMED_ADAPTIVE":
            code = 0
        return code
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    raise SystemExit(main())
