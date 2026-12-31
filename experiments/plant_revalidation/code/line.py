"""Concurrent welding, optical inspection and loaded material delivery on one Isaac stage."""
import gzip
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path.cwd()
import csv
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
    from fdw_sim.visualization.physical_grasp_test import ContactEvidence
    from fdw_sim.visualization.pipe_lift import initialize_arm, build_experiment
    from fdw_sim.visualization.scene_builder import SceneBuilder, SceneConfig
    from fdw_sim.visualization.pipe_transfer import monitor_environment
    from fdw_sim.visualization import tool_change as change, weld_trace as trace
    from fdw_sim.visualization.tool_rack import build_rack
    from fdw_sim.visualization import inspection_transfer as trial
    from fdw_sim.visualization.inspection_bench import build_inspection_bench
    from fdw_sim.visualization.inspection_evidence import InspectionEvidence
    from fdw_sim.visualization.inspection_receiver import build_receiver
    from fdw_sim.visualization.inspection_route import InspectionRoute
    from fdw_sim.visualization.gripper_mount_test import StationaryArmGuard
    from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
    from fdw_sim.visualization.pipe_transfer import build_target
    from fdw_sim.visualization.robot_model_export import _usd_rigid_matrix
    from pxr import UsdShade

    from fdw_sim.visualization import multi_supply as supply, line_welding, multi_line as batch
    from fdw_sim.visualization.parallel_vision import ParallelVision
    from fdw_sim.visualization import parallel_fleet as traffic, parallel_line as line, parallel_metrics
    from fdw_sim.visualization.parallel_return import seek_reweld
    from fdw_sim.visualization import pipe_transfer as intake, sort_transfer as sort
    from fdw_sim.visualization.weld_clamps import build_clamps
    from fdw_sim.visualization.tool_change_evidence import require_clamp, evaluate_change, guard_tools
    from fdw_sim.visualization.production_line import (
        FeedingAudit, wrist_return, decision, check_rest, verify_result)
    from fdw_sim.visualization.multi_motion import RACKS, build_outputs, plan_sort, plan_return, ReturnAudit

    route, feed = InspectionRoute(), supply.SupplyRoute()
    survey = json.loads(args.survey.read_text(encoding="utf-8"))
    fleet = traffic.Fleet(survey)
    report["fleet_plan"] = fleet.audit
    plan = line.plan(fleet, route)
    if args.dock_check:
        FAULTS.clear()
        FAULTS[(1,'SUPPLY_DOCK')]='drop'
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
    parts = list(batch.GAPS)
    fixtures = [build_experiment(stage, np.zeros(3), .25, with_cradle=False, block_path="/World/"+part)
                for part in parts]
    build_target(stage, bench, fixtures[0])
    material = UsdShade.Material.Get(stage, "/World/TestMaterial")
    mobile_seat, deck, cradle, show_carrier = trial.build_carrier(stage, material)
    seat_b, deck_b, cradle_b, show_b = traffic.build_second(stage, material)
    if math.dist(seat_b, mobile_seat) > 1e-6:
        raise ValueError("incompatible decks")
    feeders = supply.build_infeed(stage, material, mobile_seat, fixtures, show_carrier)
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
    _, paths = trial.plan(model, mobile_seat, sort.SEAT)
    q2_start = paths["UNLOAD_APPROACH"][0]
    park = wrist_return(paths["INSPECT_CLEAR"][-1], model.limits)
    mount2, pads2 = build_receiver(stage, identifier, default, setup,
        resolve_robot_usd_path(ROBOT_CATALOG["fanuc_crx10ia"]), q2_start, base)
    model2 = UsdMountedArmModel(stage, mount2)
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
    vision = ParallelVision(stage, dict(zip(parts, fixtures)), dt, batch.GAPS, camera_path=station["camera_path"])
    report.update(fixtures=fixtures, dt_sec=dt, synthetic_gaps_deg=batch.GAPS, cycles=[], occupancy={},
                  stage_origin_m=PIPE_BASE_XYZ_M, station=station, deck=deck, cradle=cradle, cradle_b=cradle_b, deck_b=deck_b,
                  feeders=feeders, outputs=outputs, clamps=clamps, rack=rack,
                  mobile_seat_m=mobile_seat.tolist(), sequence=[],
                  scope="3 free 250 g test pipes, kinematic forks and two AMRs, prescribed optical rotation",
                  physical_rotation_verified=False, wheel_physics_verified=False,
                  real_weld_quality_verified=False, physical_shipment_verified=False,
                  automatic_rework=True, max_repair_passes=1)
    ticks = log.output.with_suffix(".ticks")
    ticks.mkdir()
    capture = viewport = hud = None
    if not args.headless or args.capture or args.record:
        from omni.kit.viewport.utility import get_active_viewport
        from fdw_sim.visualization.transfer_view import TransferCapture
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
            viewport.resolution=(1280,720)
        if args.capture:
            capture = TransferCapture(viewport, log.output.with_suffix(".frames"), dt, fps=args.fps)
        if not args.headless:
            import omni.ui as ui
            window = ui.Window("FDW-OPS   |   Parallel line", width=790, height=120)
            window.position_x, window.position_y = 48, 638
            with window.frame:
                with ui.VStack():
                    hud = ui.Label("TUBE_01", style={"font_size": 21})
                    detail = ui.Label("Ready", style={"font_size": 18})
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
    report["drives"] = art.configure_primary_damping(index, 10.)
    servo = PrimaryPositionServo(lambda: art.get_joint_positions()[index],
                                 lambda q: art.set_primary_target(q, index), setup["limit_rad"], dt)
    receiver = NativeGripperArticulation(prim_path=mount2["arm_articulation_path"])
    receiver.initialize(physics_sim_view=art._simulation_view)
    guard = StationaryArmGuard(receiver._view)
    idx = receiver.dof_names.index("finger_joint")
    report["receiver_drives"] = receiver.configure_primary_damping(idx, 10.)
    servo2 = PrimaryPositionServo(lambda: receiver.get_joint_positions()[idx],
                                  lambda q: receiver.set_primary_target(q, idx), setup["limit_rad"], dt)
    carrier = art._simulation_view.create_rigid_body_view("/World/Carrier")
    if carrier.count != 1 or np.max(abs(guard.start-q2_start)) > .01:
        raise ValueError("missing mobile carrier or receiver start mismatch")
    body = art._simulation_view.create_rigid_body_view
    carrier_b = body(traffic.ROOT_B)
    if carrier_b.count != 1:
        raise ValueError("missing inbound carrier")
    forks = [body(f["body_path"]) for f in feeders]
    if any(f.count != 1 for f in forks):
        raise RuntimeError("missing feed forks")
    pipes = [body(f["block_path"]) for f in fixtures]
    for pipe, fixture in zip(pipes, fixtures):
        if pipe.count != 1 or not math.isclose(float(pipe.get_masses().flat[0])*fixture["kilograms_per_unit"],
                                                 .25, rel_tol=1e-4):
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
    dt_steps = 120//args.fps if args.capture else 5
    desired, desired2 = initial, q2_start
    open_rad = math.radians(4.)
    indices = np.array([0], np.int32)
    cycles = report["cycles"]
    for n, j in enumerate(line.JOBS):
        cycles.append(dict(part_id=parts[j], attempt=2 if n == 3 else 1, pipe_path=fixtures[j]["block_path"]))
    occupancy = report["occupancy"]
    current_a = feed.sample("INFEED_SETTLE", 0.)
    starts, group_rows, group_starts = {}, {}, {}
    for number, s in enumerate(plan):
        starts.setdefault(s["begin"], []).append(number)
    active = {}
    verdict = ""
    approaches, deliveries, sorts, audits, moves = {}, {}, {}, {}, {}
    history = []
    count_done = 0
    triples = report["synchronized_views"] = []
    if capture:
        from omni.kit.viewport.utility import capture_viewport_to_file
        from fdw_sim.visualization.transfer_view import _finished_png
        gallery = log.output.with_suffix(".views")
        gallery.mkdir()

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
        if scan["pipe_path"] != cycle["pipe_path"]:
            raise ValueError("optical identity mismatch")
        cycle.update(scan=scan, calibration=vision.calibration, scan_step=tick, scan_physics_step=stepper.steps)
        order = cycle["decision"] = decision(scan, part)
        name = cycle["slot"] = batch.slot_for(order, part, occupancy)
        verdict = f"{part}  {order['verdict']}  {order['score']:.3f}  ->  {name}"
        print("[LINE]", verdict, flush=True)
        log.event("RACK_SELECTED", cycle=n, slot=name, **order)
        sorting = sorts[n] = plan_sort(model, name)
        if np.max(abs(sorting["APPROACH_OPEN"][0]-desired2)) > 1.e-4:
            raise ValueError("discontinuous sorting approach")
        audits[n] = FeedingAudit(dt, sort.SEAT, RACKS[name], sort.TRAVEL_Z, base, name)

    def draw(s, tick):
        group, phase, n = s["group"], s["phase"], s["cycle"]
        i = line.JOBS[n-1]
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

    import contextlib
    from fdw_sim.visualization.transfer_view import _finished_png
    if args.record:
        from omni.kit.viewport.utility import capture_viewport_to_file
        (args.output_dir/'frames').mkdir()
    images=(args.output_dir/'frames.csv').open('x',newline='',buffering=1)
    media=csv.writer(images,lineterminator='\n')
    media.writerow('index tick wall view phase cycle fault state'.split())
    fc=0
    def take(kind,segment=None,fault='clean',state='RUN'):
        nonlocal fc
        if not args.record:return
        show_carrier(vehicles[0])
        show_b(vehicles[1])
        supply.show_infeed(stage,measured)
        view.GetFocalLengthAttr().Set(18. if kind=='wide' else 24.)
        if kind=='wide':
            look([-.35,-16.8,20.1],[-.35,-2.9,-.05])
        elif kind=='close':
            look(trace.TARGET+[-.43,.86,.28],trace.TARGET+[-.025,.035,.09])
        elif kind=='sort':
            look(target+[-.96,-.95,.6],target+[.18,.0,.19])
        else:draw(segment,tick)
        for _ in range(3):app.update()
        path=args.output_dir/'frames'/f'{fc:05d}.png'
        capture_viewport_to_file(viewport,str(path))
        for _ in range(105):
            app.update()
            if _finished_png(path):break
            time.sleep(.004)
        if not _finished_png(path) or vision.camera.timeline.is_playing():
            raise RuntimeError('capture failure '+str(path))
        phase=segment['phase'] if segment else '+'.join(s['phase'] for s in active.values())
        media.writerow([fc,tick,stepper.steps,kind,phase,segment['cycle'] if segment else 0,fault,state])
        fc+=1

    gate_file=(args.output_dir/'gates.jsonl').open('x',buffering=1)
    guards={}
    results=[]
    def admission(tick,s,row,number):
        local_time=tick-s['end']
        if local_time == -30:guards[number]=Barrier(s,args.policy,args.clean)
        barrier=guards[number]
        n=s['cycle']
        item=line.JOBS[n-1]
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
            if elapsed%12==0:
                take('sort' if n==3 else 'close',s,barrier.fault,'HOLD')
            # Hold only at stationary handoffs. No teleporting the pipe or moving clocks backwards.
            drive(carrier,current_a)
            drive(carrier_b,fleet.sample_b(tick*dt))
            arm.set_dof_position_targets(np.array([desired],np.float32),indices)
            guard.hold(desired2)
            servo.command(jaw)
            servo2.command(jaw2)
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
            if args.dock_check and tick==5257:
                # Isolated protocol. One handoff and the first 60 steps of its successor.
                assert len(results)==1 and results[0]['scheduled']==5196 and results[0]['held']==180
                assert stepper.steps==5256+180
                follow=group_rows[1,'LOAD']
                move=1000*math.dist(follow[0]['tcp_m'],follow[-1]['tcp_m'])
                if not move>.1:raise RuntimeError('no response at dock release')
                gate_file.close()
                images.close()
                report['dock_check']=dict(gate=results[0],physics_ticks=stepper.steps,first_60_tcp_mm=move)
                report['status']='PASSED_DOCK_CHECK_ONLY'
                world.pause()
                vision.close()
                return
            if not app.is_running():
                raise RuntimeError("viewer closed before test completed")
            for number in starts.get(tick-1, ()):
                s = active[number] = plan[number]
                group, phase, n = s["group"], s["phase"], s["cycle"]
                cycle = cycles[n-1]
                key = n, group
                if key not in group_rows:
                    group_starts[key] = tick-1
                    group_rows[key] = []
                log.event("PHASE_STARTED", number=number, **s)
                print("[LINE]", tick-1, n, s["part_id"], group, phase, flush=True)
                if line.vacant(s):
                    continue
                if group == "LOAD" and phase == "APPROACH_OPEN":
                    if n == 4 and not cycles[0].get("rework_pickup"):
                        raise ValueError("no authorized repair transfer")
                    approaches[n] = FeedingAudit(dt, mobile_seat, intake.TARGET, intake.TRAVEL_Z)
                    deliveries[n] = InspectionEvidence(dt, trace.TARGET, target)
                if group == "TRACE" and phase == "CLEAR_RACK":
                    prior = cycles[0]["decision"] if n == 4 else None
                    weld = vision.start(s["part_id"], repair=prior)
                    cycle["weld_samples"] = weld.rows
                if group == "RESET":
                    if phase == "SEEK_REWELD":
                        if occupancy.get("REWELD") != s["part_id"] or cycle["decision"]["verdict"] != "REWORK":
                            raise ValueError("no authorized rework in the amber rack")
                        moves[n, phase] = seek_reweld(model, sorts[3], sorts[n])
                    elif phase == "EMPTY_TO_SEAT":
                        for p, _, fn in plan_return(model, sorts[n], paths, rework=False):
                            moves[n, p] = fn
                if group == "RELOAD":
                    if phase == "WRIST_RESTORE":
                        reload_audit = ReturnAudit(dt, base, mobile_seat)
                        for p, _, fn in plan_return(model, sorts[n], paths, rework=True):
                            moves[n, p] = fn
                    reload_audit.before(phase)
                if group == "COUPLE" and phase in change.SWITCH:
                    locks.switch(phase, group_rows[key], dt)
                if group == "RETURN" and phase in ("RELEASE_TORCH", "LOCK_GRIPPER"):
                    trial.switch(locks, phase, group_rows[key], dt)
                if group == "DELIVER":
                    evidence = deliveries[n]
                    if phase.endswith("_LIFT"):
                        evidence.require_pick()
                    if phase.endswith("_OPEN"):
                        evidence.require_release()
                    if phase == "TRANSPORT":
                        evidence.require_departure()
                if group in ("LOAD", "SORT"):
                    (approaches if group == "LOAD" else audits)[n].before(phase)

            current_a = line.drive_a(active.values(), tick, current_a, feed, route)
            drive(carrier, current_a)
            drive(carrier_b, fleet.sample_b(tick*dt))
            assigned = {}
            jaw = jaw2 = open_rad
            for number, s in active.items():
                if line.vacant(s):
                    continue
                group, phase, n = s["group"], s["phase"], s["cycle"]
                item = line.JOBS[n-1]
                if item in assigned:
                    raise ValueError("overlapping operations on one part")
                assigned[item] = number
                u = (tick-s["begin"])/(s["end"]-s["begin"])
                contacts[item].pads = pads2 if line.receiver(group, phase) else setup["pad_paths"]
                if group in ("INDEX", "SUPPLY"):
                    supply.command_infeed(forks, mobile_seat, item, phase, u, meters)
                elif group == "LOAD":
                    desired, jaw = intake.command(incoming, phase, u)
                elif group == "COUPLE":
                    desired, fraction = change.command(exchange, phase, u)
                elif group == "TRACE":
                    desired, angle, _, material_angle = trace.command(welding, phase, (tick-s["begin"])*dt)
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
            servo.command(jaw)
            servo2.command(jaw2)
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
            poses = [trace.body_pose(pipe.get_transforms()[0], meters) for pipe in pipes]
            measured = [f.get_transforms()[0, :3].astype(float)*meters for f in forks]
            coupler = any(s["group"] == "COUPLE" for s in active.values())
            obs = locks.observe(model, q, clamps if coupler else None)
            cache = UsdGeom.XformCache()
            feedback = dict(step=tick, tubes={}, forks_m=[f.tolist() for f in measured],
                            carriers=positions, q_rad=q.tolist(), receiver_rad=q2.tolist())
            sensor = None
            for item, observer in enumerate(contacts):
                part = parts[item]
                f = observer.read()
                loads = list(observer.support_forces.values())
                pads = [f["left"], f["right"]]
                pos, axis = poses[item][:3, 3], poses[item][:3, 1]
                tube = feedback["tubes"][part] = dict(center_m=pos.tolist(), axis=axis.tolist(),
                                                      pads_n=pads, slot=None, support_n=[], kind="active")
                if item not in assigned:
                    slot = next((k for k, v in occupancy.items() if v == part), None)
                    if slot is None:
                        offset = 16
                        supply.check_waiting(pos, axis, loads[16:20], measured[item], tick)
                    else:
                        offset = 20+4*list(RACKS).index(slot)
                        batch.check_parked(pos, axis, pads, loads[offset:offset+4], outputs[slot]["center_stage_m"])
                    if max(pads+loads[:offset]+loads[offset+4:]) > .01:
                        raise ValueError(f"stray contact on idle part {part}")
                    tube.update(slot=slot, support_n=loads[offset:offset+4], kind="parked" if slot else "waiting")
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
                        weld.update(phase, angle, material_angle, model, q, locks, pipes[item], torch)
                    else:
                        trial.check_locks(row)
                    if group in ("TRACE", "RETURN") and (tick-s["begin"]-1) % 12 == 0:
                        require_clamp(history, trace.TARGET, dt)
                elif group in ("LOAD", "SORT", "RELOAD", "DELIVER", "RESET", "CLEAR"):
                    if second or group == "LOAD" or phase != "TRANSPORT":
                        predicted = (model2.predict(q2) if second else model.predict(q))[1]
                        if not math.dist(predicted[:3, 3], row["tcp_m"]) < .002:
                            raise RuntimeError("gripper TCP feedback mismatch")
                if group in ("INDEX", "SUPPLY"):
                    u = (tick-s["begin"])/(s["end"]-s["begin"])
                    supply.check_forks(measured, mobile_seat, item, phase, u)
                    row["infeed_m"] = measured[item].tolist()
                    if max(rails[:4]+rails[8:16]+rails[20:]) > .01:
                        raise RuntimeError("foreign support during supply")
                    if group == "INDEX":
                        supply.check_waiting(pos, axis, rails[16:20], measured[item], tick)
                        if max(pads+rails[4:8]) > .01:
                            raise ValueError("unexpected contact while indexing")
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
            world_log.write(json.dumps(feedback, allow_nan=False, separators=(",", ":"))+"\n")
            weld2 = next((s for s in active.values() if s["cycle"] == 2 and s["phase"] == "WELD"), None)
            raw3 = next((s for s in active.values() if s["cycle"] == 3 and s["phase"] == "SUPPLY_TRANSPORT"), None)
            sync = sensor and sensor[0] == 1 and weld2 and raw3 and (sensor[2]-1) % 20 == 0
            if viewport and (tick % dt_steps == 0 or sync):
                show_carrier(vehicles[0])
                show_b(vehicles[1])
                supply.show_infeed(stage, measured)
                if hud is not None:
                    hud.text = f"{tick*dt:6.1f}s    " + "    ".join(
                        s["part_id"][-2:]+" "+s["phase"] for s in active.values() if not line.vacant(s))
                    detail.text = verdict or "A   process transfer    |    B   material supply"
            if sensor:
                n, item, rel = sensor
                scan = vision.scan_tick(app, poses[item], parts[item], log.output.with_suffix(".rgb")/f"{n:02d}", rel)
                if scan is not None:
                    select(n, scan)
                if sync and capture:
                    sector = (rel-1)//20
                    for name, view_segment in (("weld", weld2), ("supply", raw3)):
                        draw(view_segment, tick)
                        # Flush the previous viewport render while the physics clock stays fixed.
                        for _ in range(2):
                            vision.camera.rep.orchestrator.step(rt_subframes=2, delta_time=0., wait_for_render=True)
                        path = gallery/f"{name}_{sector:03d}.png"
                        capture_viewport_to_file(viewport, str(path))
                        for _ in range(40):
                            app.update()
                            if _finished_png(path):
                                break
                        if not _finished_png(path) or stepper.steps != tick or vision.camera.timeline.is_playing():
                            raise RuntimeError("missing synchronized render or physics clock advanced")
                    if path.read_bytes() == (gallery/f"weld_{sector:03d}.png").read_bytes():
                        raise RuntimeError("duplicate scene views at one exposure")
                    triples.append(dict(step=tick, sector=sector))
            if viewport and not args.record and tick % dt_steps == 0:
                def priority(s):
                    if line.vacant(s):
                        return -1
                    if s["phase"] == "WELD":
                        return 10
                    return {"RELOAD": 9, "SORT": 8, "LOAD": 7, "DELIVER": 6, "TRACE": 5,
                            "COUPLE": 4, "RETURN": 4, "SUPPLY": 3, "VISION": 2}.get(s["group"], 1)
                draw(max(active.values(), key=priority), tick)
            for num,seg in active.items():
                if condition(seg) and tick>=seg['end']-30:
                    admission(tick,seg,group_rows[seg['cycle'],seg['group']][-1],num)
            if args.record:
                if tick in (1,140088) or tick%240==0 or (38052<=tick<=39756 and tick%60==0):take('wide')
                if 14160<=tick<=15396 and tick%12==0:take('close',next(iter(active.values())),'noise' if not args.clean else 'clean')
                if 85380<=tick<=86040 and tick%12==0:take('sort',next(iter(active.values())),'drop' if not args.clean else 'clean')
                if tick%120==0 and tick//120 in (3,12,23,38,53,67,85,107,130,137,153,198,203,218,248,270,286,317,320,324,328,330,333,354,365,452,516,547,618,663,691,733,784,827,870,938,1027,1116,1158):
                    for seg in active.values():
                        if not line.vacant(seg):take('detail',seg)
            if capture:
                capture.tick()
                if capture.error or tick == 12*dt_steps and not _finished_png(capture.directory/"00000.png"):
                    raise RuntimeError(capture.error or "no viewport frames, check RTX renderer")
            if not args.headless and not args.capture:
                time.sleep(max(0., started+tick*dt-time.monotonic()))
            for number, s in list(active.items()):
                if tick != s["end"]:
                    continue
                group, phase, n = s["group"], s["phase"], s["cycle"]
                cycle = cycles[n-1]
                part = cycle["part_id"]
                item = line.JOBS[n-1]
                rows = group_rows[n, group]
                last = None
                if not line.vacant(s):
                    save_phase(number, rows[-(tick-s["begin"]):])
                    last = rows[-1]
                if group == "SUPPLY":
                    cycle["supply"] = fleet.feeds[item].check(rows, mobile_seat, dt)
                elif group == "LOAD" and phase == "RETRACT_OPEN":
                    cycle["loading"] = approaches[n].finish()
                elif group == "COUPLE" and phase == "VERIFY_TORCH":
                    cycle["coupling"] = verify_result(evaluate_change(rows, change.TARGET, dt))
                elif group == "TRACE" and phase == "RETRACT":
                    cycle["welding"] = weld.finish()
                elif group == "RELEASE":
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
                log.event("PHASE_DONE", number=number, **s, last=last)
                del active[number]
                count_done += 1
    world.pause()
    if count_done != len(plan) or active:
        raise ValueError("incomplete production schedule")
    report["sequence"] = plan
    report["physics"] = stepper.diagnostics()
    report["fleet"] = fleet.summary()
    if capture:
        report["capture"] = capture.finish(app)
        if not report["capture"]["complete"] or not triples or any(
                not (gallery/f"{name}_{r['sector']:03d}.png").is_file()
                for r in triples for name in ("supply", "weld")):
            raise RuntimeError("incomplete recording")
    line.validate_results(cycles, occupancy)
    report["summary"] = parallel_metrics.analyze(plan, cycles)
    gate_file.close()
    images.close()
    if len(results)!=45 or stepper.steps!=tick+sum(z['held'] for z in results):
        raise RuntimeError('incomplete handoffs')
    plant=dict(policy=args.policy,nominal_ticks=tick,physics_ticks=stepper.steps,frames=fc,
               held=sum(z['held'] for z in results),gates=results,nominal_seconds=tick*dt,actual_seconds=stepper.steps*dt,
               finished_per_h=3*3600/(stepper.steps*dt),accepted_per_h=2*3600/(stepper.steps*dt))
    report['revalidation']=plant
    (args.output_dir/'plant.json').write_text(json.dumps(plant,indent=2))
    vision.close()
    report["status"] = "PASSED_SIMULATED_PARALLEL_LINE"
    if hud is not None:
        hud.text = "3 PIPES   |   4 INSPECTIONS   |   1 REPAIR"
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
    p.add_argument("--capture", action="store_true")
    p.add_argument("--survey", type=Path, required=True)
    p.add_argument("--fps", type=int, choices=(3, 4, 5, 6, 8, 10, 12), default=4)
    p.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    p.add_argument('--dock-check',action='store_true',help='First dock dropout and approach only')
    args = p.parse_args()
    if args.dock_check and (args.policy!='LIVE' or args.clean or args.capture or args.record or not args.headless):
        p.error('Dock check requires headless LIVE without external capture')
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="parallel_line")
    from isaacsim import SimulationApp
    options = ["--/app/useFabricSceneDelegate=false"]
    root = os.environ.get("ISAAC_NUCLEUS_DIR")
    if root and Path(root).is_dir():
        options.append("--/persistent/isaac/asset_root/default="+root)
    app = SimulationApp({"headless": args.headless, "extra_args": options, "anti_aliasing": 0,
                         "renderer": "PathTracing", "samples_per_pixel_per_frame": 1,
                         "max_bounces": 3, "denoiser": True,
                         "disable_viewport_updates": args.headless and not args.capture and not args.record,"width":1280,"height":720})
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
        if report["status"] in ("PASSED_SIMULATED_PARALLEL_LINE","PASSED_DOCK_CHECK_ONLY"):
            code = 0
        return code
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    raise SystemExit(main())
