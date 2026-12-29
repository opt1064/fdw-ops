"""Continuous three-pipe batch with measured REWORK recirculation on one Isaac stage."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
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
    from fdw_sim.visualization.multi_vision import MultiVision
    from fdw_sim.visualization import pipe_transfer as intake, sort_transfer as sort
    from fdw_sim.visualization.weld_clamps import build_clamps
    from fdw_sim.visualization.tool_change_evidence import require_clamp, evaluate_change, guard_tools
    from fdw_sim.visualization.production_line import (
        FeedingAudit, wrist_return, decision, check_rest, verify_result)
    from fdw_sim.visualization.multi_motion import RACKS, build_outputs, plan_sort, plan_return, ReturnAudit

    route, feed = InspectionRoute(), supply.SupplyRoute()
    survey = json.loads(args.survey.read_text(encoding="utf-8"))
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
                                             [p for name in RACKS for p in outputs[name]["support_paths"]]))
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
    vision = MultiVision(stage, dict(zip(parts, fixtures)), dt, batch.GAPS, camera_path=station["camera_path"])
    report.update(fixtures=fixtures, dt_sec=dt, synthetic_gaps_deg=batch.GAPS, cycles=[], occupancy={},
                  stage_origin_m=PIPE_BASE_XYZ_M, station=station, deck=deck, cradle=cradle,
                  feeders=feeders, outputs=outputs, clamps=clamps, rack=rack,
                  mobile_seat_m=mobile_seat.tolist(), sequence=[],
                  scope="3 free 250 g test pipes, kinematic forks and AMR, prescribed optical rotation",
                  physical_rotation_verified=False, wheel_physics_verified=False,
                  real_weld_quality_verified=False, physical_shipment_verified=False,
                  automatic_rework=True, max_repair_passes=1)
    ticks = log.output.with_suffix(".ticks")
    ticks.mkdir()
    capture = viewport = hud = None
    if not args.headless or args.capture:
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
        if args.capture:
            capture = TransferCapture(viewport, log.output.with_suffix(".frames"), dt, fps=args.fps)
        if not args.headless:
            import omni.ui as ui
            window = ui.Window("FDW-OPS   |   Production line", width=590, height=120)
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
    expected_carrier = mobile_seat.copy()
    expected_yaw = 0.
    occupancy = report["occupancy"]
    section = None
    samples = []

    def schedule():
        for item, part_id in enumerate(parts):
            prior = None
            for attempt in (1, 2):
                current = dict(part_id=part_id, attempt=attempt, pipe_path=fixtures[item]["block_path"])
                report["cycles"].append(current)
                for trip in batch.processing(feed, route, item, attempt, supply.INDEX_SEC):
                    yield item, current, prior, *trip, None
                repair = current["decision"]["verdict"] == "REWORK"
                if repair and attempt == 2:
                    raise ValueError("repair limit reached, part retained in REWELD")
                if repair or item+1 < len(parts):
                    for key, seconds, command in plan_return(model, sorting, paths, rework=repair):
                        yield item, current, prior, "RELOAD" if repair else "RESET", key, seconds, command
                    if max(abs(desired2-q2_start)) > .001:
                        raise ValueError("receiver not clear of AMR")
                    if repair:
                        current["rework_pickup"] = reload_audit.finish()
                        if occupancy.pop("REWELD") != part_id:
                            raise ValueError("lost identity at rework pickup")
                        yield item, current, prior, "BACK", "BACK_LOADED", route.duration, None
                    else:
                        yield item, current, prior, "BACK", "BACK_EMPTY", route.duration, None
                        yield item, current, prior, "BACK", "BACK_STOCK", feed.duration, None
                if not repair:
                    break
                prior = current["decision"]

    for item, cycle, prior, group, phase, duration, motion in schedule():
        part, turn = parts[item], len(report["cycles"])
        fixture, pipe, contact = fixtures[item], pipes[item], contacts[item]
        segment = dict(cycle=turn, part_id=part, group=group, phase=phase, begin=stepper.steps)
        if group != section:
            section, start_step, group_rows = group, stepper.steps, []
            if group in ("INDEX", "SUPPLY", "LOAD"):
                verdict = "REWORK   |   second pass" if prior else "In process"
            if group == "LOAD":
                approach = FeedingAudit(dt, mobile_seat, intake.TARGET, intake.TRAVEL_Z)
                evidence = InspectionEvidence(dt, trace.TARGET, target)
            if group == "TRACE":
                weld = vision.start(part, repair=prior)
                cycle["weld_samples"] = weld.rows
            if group == "RELOAD":
                reload_audit = ReturnAudit(dt, base, mobile_seat)
        log.event("PHASE_STARTED", **segment)
        print("[LINE]", turn, part, group, phase, stepper.steps, flush=True)
        if hud is not None:
            hud.text = f"{part}   |   {cycle['attempt']}/2   |   {group}   |   {phase}"
            detail.text = verdict
        if group == "VISION":
            check_rest(samples[-1], target, "target_n")
            if viewport:
                viewport.camera_path = station["camera_path"]

            def display_scan(k, rgb, row):
                if hud is not None:
                    detail.text = f"RGB   {2*k:03d} / 360 deg    |    Width   {row['width_px']} px"

            photos = log.output.with_suffix(".rgb")/f"{turn:02d}"
            scan = vision.scan(app, pipe_pose, part, photos, display_scan)
            cycle.update(scan=scan, calibration=vision.calibration, scan_step=stepper.steps)
            if not np.allclose(trace.body_pose(pipe.get_transforms()[0], meters), pipe_pose, atol=1e-6):
                raise ValueError("pipe moved during optical sampling")
            order = cycle["decision"] = decision(scan, part)
            name = cycle["slot"] = batch.slot_for(order, part, occupancy)
            verdict = f"{order['verdict']}    {order['score']:.3f}      ->      {name}"
            print("[LINE]", verdict, flush=True)
            log.event("RACK_SELECTED", cycle=turn, slot=name, **order)
            if viewport:
                viewport.camera_path = view.GetPath()
            sorting = plan_sort(model, name)
            if np.max(abs(sorting["APPROACH_OPEN"][0]-desired2)) > 1.e-4:
                raise ValueError("discontinuous sorting approach")
            dispatch = FeedingAudit(dt, sort.SEAT, RACKS[name], sort.TRAVEL_Z, base, name)
            segment["end"] = stepper.steps
            batch.record(ticks, report, segment, [])
            log.event("PHASE_DONE", **segment)
            continue
        if group == "RELOAD":
            reload_audit.before(phase)
        if group == "COUPLE" and phase in change.SWITCH:
            locks.switch(phase, group_rows, dt)
        if group == "RETURN" and phase in ("RELEASE_TORCH", "LOCK_GRIPPER"):
            trial.switch(locks, phase, group_rows, dt)
        if group == "DELIVER":
            if phase.endswith("_LIFT"):
                evidence.require_pick()
            if phase.endswith("_OPEN"):
                evidence.require_release()
            if phase == "TRANSPORT":
                evidence.require_departure()
        if group in ("LOAD", "SORT"):
            audit = approach if group == "LOAD" else dispatch
            audit.before(phase)
        second = (phase.startswith(("UNLOAD_", "INSPECT_")) or phase == "TO_INSPECTION"
                  or group in ("CLEAR", "SORT", "RELOAD", "RESET"))
        contact.pads = pads2 if second else setup["pad_paths"]
        count = round(duration/dt)
        started = time.monotonic()
        for i in range(count):
            if not app.is_running():
                raise RuntimeError("viewer closed before test completed")
            u = (i+1)/count
            jaw = open_rad
            if group in ("INDEX", "SUPPLY"):
                supply.command_infeed(forks, mobile_seat, item, phase, u, meters)
            if group in ("SUPPLY", "BACK") or phase == "TRANSPORT":
                if group == "SUPPLY":
                    x, y, expected_yaw = feed.sample(phase, u)
                elif group == "BACK":
                    if phase == "BACK_STOCK":
                        x, y, expected_yaw = feed.sample("SUPPLY_TRANSPORT", 1.-u)
                    else:
                        x, y, expected_yaw = route.sample((1.-u)*duration)
                else:
                    x, y, expected_yaw = route.sample(u*duration)
                expected_carrier[:2] = np.array([x, y])-PIPE_BASE_XYZ_M[:2]
                target_pose = [*(expected_carrier/meters), 0., 0., math.sin(expected_yaw/2), math.cos(expected_yaw/2)]
                carrier.set_kinematic_targets(np.array([target_pose], np.float32), indices)
            if motion is not None:
                desired2, jaw = motion(u)
            elif group == "LOAD":
                desired, jaw = intake.command(incoming, phase, u)
            elif group == "COUPLE":
                desired, fraction = change.command(exchange, phase, u)
            elif group == "TRACE":
                desired, angle, _, material_angle = trace.command(welding, phase, (i+1)*dt)
            elif group in ("RETURN", "DELIVER"):
                if second:
                    desired2, jaw = trial.command(paths, phase, u, desired2)
                else:
                    desired, jaw = trial.command(paths, phase, u, desired)
            elif group == "CLEAR":
                origin = paths["INSPECT_CLEAR"][-1]
                desired2 = origin+(park-origin)*intake.smooth(u/.93)
            elif group == "SORT":
                # Preserve the closure ramp, then hold the target to preload both pads.
                progress = min(1., u*duration/sort.DURATIONS[phase]) if phase == "CLOSE_CONTACT" else u
                desired2, jaw = intake.command(sorting, phase, progress)
            if phase in ("CLAMP_CLOSE", "UNCLAMP"):
                if phase == "UNCLAMP":
                    fraction = 1.-intake.smooth(u/.72)
                for drive in drives:
                    if not drive.Set(fraction*clamps["nominal_command_m"]/meters):
                        raise RuntimeError("clamp command failed")
            arm.set_dof_position_targets(np.array([desired], np.float32), indices)
            guard.hold(desired2)
            servo.command(open_rad if second else jaw)
            servo2.command(jaw if second else open_rad)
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
            forces = contact.read()
            rails = list(contact.support_forces.values())
            pipe_pose = trace.body_pose(pipe.get_transforms()[0], meters)
            base_pose = trace.body_pose(carrier.get_transforms()[0], meters)
            center = pipe_pose[:3, 3]
            vehicle = base_pose[:3, 3]
            yaw = math.atan2(base_pose[1, 0], base_pose[0, 0])
            if (math.dist(vehicle, expected_carrier) > .001 or abs(math.remainder(yaw-expected_yaw, math.tau)) > .001):
                raise RuntimeError(f"carrier tracking failure {vehicle} {yaw} vs {expected_carrier} {expected_yaw}")
            obs = locks.observe(model, q, clamps if group == "COUPLE" else None)
            active = mount2 if second else mount
            tcp = _usd_rigid_matrix(UsdGeom.XformCache(), stage.GetPrimAtPath(active["tcp_candidate_path"]), meters)
            row = dict(group=group, phase=phase, time_s=stepper.steps*dt, center_m=center.tolist(),
                       axis=pipe_pose[:3, 1].tolist(), tcp_m=tcp[:3, 3].tolist(),
                       q_rad=q.tolist(), receiver_rad=q2.tolist(), cradle_m=vehicle.tolist(), yaw_rad=yaw,
                       pads_n=[forces["left"], forces["right"]], source_n=rails[:4], cradle_n=rails[4:8],
                       target_n=rails[8:12], clamp_n=rails[12:16], infeed_n=rails[16:20],
                       rack_n={name: rails[20+4*j:24+4*j] for j, name in enumerate(RACKS)},
                       other_n=contact.unexpected_force_n)
            measured = [f.get_transforms()[0, :3].astype(float)*meters for f in forks]
            if group in ("INDEX", "SUPPLY"):
                supply.check_forks(measured, mobile_seat, item, phase, u)
            row.update(idle={}, forks_m=[f.tolist() for f in measured])
            for j, observer in enumerate(contacts):
                if j == item:
                    continue
                f = observer.read()
                loads = list(observer.support_forces.values())
                idle = trace.body_pose(pipes[j].get_transforms()[0], meters)
                p, axis, pads = idle[:3, 3], idle[:3, 1], [f["left"], f["right"]]
                slot = None
                if j > item:
                    offset = 16
                    supply.check_waiting(p, axis, loads[16:20], measured[j], stepper.steps)
                else:
                    slot = next(k for k, v in occupancy.items() if v == parts[j])
                    offset = 20+4*list(RACKS).index(slot)
                    batch.check_parked(p, axis, pads, loads[offset:offset+4], outputs[slot]["center_stage_m"])
                if max(pads+loads[:offset]+loads[offset+4:]) > .01:
                    raise ValueError(f"stray contact on idle part {parts[j]}")
                row["idle"][parts[j]] = dict(center_m=p.tolist(), axis=axis.tolist(), slot=slot,
                                             support_n=loads[offset:offset+4], pads_n=pads, fork_m=measured[j].tolist())
            samples.append(row)
            if len(samples) > 120:
                del samples[0]
            group_rows.append(row)
            if group in ("COUPLE", "RETURN", "TRACE", "RELEASE"):
                row.update(jig_n=rails[:4], seat_gaps_m=dock.gaps, **obs)
                if max(row["pads_n"]+rails[4:12]+rails[16:]) > .01:
                    raise RuntimeError("unexpected contact at weld fixture")
                if group == "COUPLE":
                    guard_tools(row)
                elif group == "TRACE":
                    trial.check_seats(row)
                    weld.update(phase, angle, material_angle, model, q, locks, pipe, torch)
                else:
                    trial.check_locks(row)
                if group in ("TRACE", "RETURN") and i % 12 == 0:
                    require_clamp(samples, trace.TARGET, dt)
            else:
                trial.check_locks(dict(**row, seat_gaps_m=dock.gaps, **obs))
                predicted = (model2.predict(q2) if second else model.predict(q))[1]
                if not math.dist(predicted[:3, 3], row["tcp_m"]) < .002:
                    raise RuntimeError("gripper TCP feedback mismatch")
                if group == "SUPPLY":
                    row["infeed_m"] = measured[item].tolist()
                    if max(rails[:4]+rails[8:16]+rails[20:]) > .01:
                        raise RuntimeError("foreign support during supply")
                elif group == "INDEX":
                    supply.check_waiting(center, row["axis"], rails[16:20], measured[item], stepper.steps)
                    if max(row["pads_n"]+rails[:16]+rails[20:]) > .01:
                        raise ValueError("unexpected contact while indexing")
                elif group == "RELOAD":
                    reload_audit.update(row)
                elif phase == "BACK_LOADED":
                    drift = batch.back_loaded(row)
                    cycle["max_rework_drift_m"] = max(cycle.get("max_rework_drift_m", 0.), drift)
                elif group in ("BACK", "RESET"):
                    batch.check_parked(center, row["axis"], row["pads_n"], row["rack_n"][name],
                                       outputs[name]["center_stage_m"])
                    if max(rails[:20]+[sum(v) for k, v in row["rack_n"].items() if k != name]) > .01:
                        raise ValueError("wrong rack or cradle not empty")
                elif group in ("LOAD", "SORT"):
                    audit.update(row)
                elif group == "DELIVER":
                    if max(rails[12:]) > .01:
                        raise RuntimeError("unplanned support during inspection delivery")
                    evidence.update(row)
                elif group == "CLEAR":
                    check_rest(row, target, "target_n")
            if viewport and stepper.steps % dt_steps == 0:
                show_carrier(base_pose)
                t = (stepper.steps-start_step)*dt
                if group in ("INDEX", "SUPPLY"):
                    supply.show_infeed(stage, measured)
                    look(*supply.camera(phase, u, center, vehicle))
                elif group == "LOAD":
                    look(*intake.camera_view(mobile_seat, t))
                elif group == "COUPLE":
                    look(*change.camera_view(t))
                elif group == "TRACE":
                    look(*trace.camera_view(t))
                elif group == "RELEASE":
                    look(*change.camera_view(0.))
                elif group == "CLEAR":
                    look(target+[-.47, -1.22, .57], target+[0., .20, .15])
                elif group == "BACK":
                    look(*trial.camera("TRANSPORT", u, center, obs["flange_m"], vehicle))
                elif group == "RESET":
                    look(base+[-1.76, 1.7, 1.05], base+[-.04, .46, .28])
                elif group in ("SORT", "RELOAD"):
                    if group == "RELOAD" or name == "REWELD":
                        look(center+[-.56, -.98, .61], center+[0., 0., .07])
                    else:
                        look(*(base+trial.TURN @ p for p in sort.camera(phase, u, trial.TURN.T @ (center-base))))
                else:
                    look(*trial.camera(phase, u, center, obs["flange_m"], vehicle))
                app.update()
            if capture:
                capture.tick()
            if not args.headless and not args.capture:
                time.sleep(max(0., started+(i+1)*dt-time.monotonic()))
        if group == "SUPPLY":
            cycle["supply"] = feed.check(group_rows, mobile_seat, dt)
        elif group == "LOAD" and phase == "RETRACT_OPEN":
            cycle["loading"] = approach.finish()
        elif group == "COUPLE" and phase == "VERIFY_TORCH":
            cycle["coupling"] = verify_result(evaluate_change(group_rows, change.TARGET, dt))
        elif group == "TRACE" and phase == "RETRACT":
            cycle["welding"] = weld.finish()
        elif group == "RELEASE":
            for last in group_rows[-12:]:
                check_rest(last, trace.TARGET, "source_n")
                if max(last["clamp_n"]) > .01:
                    raise ValueError("clamps not open")
        elif group == "DELIVER" and phase == "INSPECT_CLEAR":
            cycle["delivery"] = verify_result(evidence.result())
        elif group == "SORT" and phase == "RETRACT_OPEN":
            cycle["sorting"] = dispatch.finish()
            batch.check_parked(center, row["axis"], row["pads_n"], row["rack_n"][name],
                               outputs[name]["center_stage_m"])
            occupancy[name] = part
            log.event("RACK_CONFIRMED", part_id=part, slot=name, occupancy=occupancy)
        segment["end"] = stepper.steps
        batch.record(ticks, report, segment, group_rows[-count:])
        log.event("PHASE_DONE", **segment, last=row)
    world.pause()
    report["physics"] = stepper.diagnostics()
    if capture:
        report["capture"] = capture.finish(app)
        if not report["capture"]["complete"]:
            raise RuntimeError("incomplete recording")
    report["summary"] = batch.finish(report, stepper.steps)
    vision.close()
    report["status"] = "PASSED_SIMULATED_MULTI_LINE"
    if hud is not None:
        hud.text = "3 PIPES   |   4 INSPECTIONS   |   1 REPAIR"
        detail.text = "   ·   ".join(k+" "+v[-2:] for k, v in occupancy.items())
        end = time.monotonic()+7.
        while app.is_running() and time.monotonic() < end:
            app.update()


def main():
    import os
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--survey", type=Path, required=True)
    p.add_argument("--fps", type=int, choices=(3, 4, 5, 6, 8, 10, 12), default=4)
    p.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    args = p.parse_args()
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="multi_line")
    from isaacsim import SimulationApp
    options = ["--/app/useFabricSceneDelegate=false"]
    root = os.environ.get("ISAAC_NUCLEUS_DIR")
    if root and Path(root).is_dir():
        options.append("--/persistent/isaac/asset_root/default="+root)
    app = SimulationApp({"headless": args.headless, "extra_args": options, "anti_aliasing": 0,
                         "renderer": "PathTracing", "samples_per_pixel_per_frame": 1,
                         "max_bounces": 3, "denoiser": True,
                         "disable_viewport_updates": args.headless and not args.capture})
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
        if report["status"] == "PASSED_SIMULATED_MULTI_LINE":
            code = 0
        return code
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    raise SystemExit(main())
