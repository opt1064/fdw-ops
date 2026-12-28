"""Post-weld tool exchange, loading, AMR transport and inspection bench unloading."""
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

    route = InspectionRoute()
    report["route"] = route.audit(json.loads(args.survey.read_text(encoding="utf-8")))
    prior = json.loads(args.weld_report.read_text(encoding="utf-8"))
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
    scene.add_ground_plane(size=34., center=(4., -2., -.85))
    bench = scene.add_cell_workbench("Weld", position=(.79, .65, -.85), size=(1.8, 1.8, .8),
                                     color=(.047, .063, .080))
    scene.add_pipe_base_plate("Weld", (-.79, -.65, .85))
    fixture = build_experiment(stage, trace.TARGET, .25, with_cradle=False)
    trial.show_seam_and_lane(stage, fixture["block_path"], prior, route)
    build_target(stage, bench, fixture)
    material = UsdShade.Material.Get(stage, "/World/TestMaterial")
    mobile_seat, deck, cradle, show_carrier = trial.build_carrier(stage, material)
    station = build_inspection_bench(stage, PIPE_BASE_XYZ_M, material)
    target, base = np.array(station["seat_m"]), np.array(station["base_m"])
    local = trial.TURN.T @ (target-base)
    seed, paths = trial.plan(model, mobile_seat, local)
    initial = trial.validate_weld(prior, seed)
    q2_start = paths["UNLOAD_APPROACH"][0]
    mount2, pads2 = build_receiver(stage, identifier, default, setup,
        resolve_robot_usd_path(ROBOT_CATALOG["fanuc_crx10ia"]), q2_start, base)
    model2 = UsdMountedArmModel(stage, mount2)
    fixture.update(support_path=fixture["jig"]["root_path"], support_paths=fixture["jig"]["support_paths"],
                   target_support_path=station["root_path"],
                   target_support_paths=cradle["support_paths"]+station["support_paths"],
                   robot_roots=[m[k]+"/" for m in (mount, mount2) for k in ("robot_path", "gripper_root_path")],
                   robot_bases=[m["arm_base_path"]+"/" for m in (mount, mount2)])
    for m in (mount, mount2):
        monitor_environment(stage, m, fixture)
    rack = build_rack(stage, change.GRIPPER, change.TORCH, mount["gripper_base_path"])
    locks = change.ToolLocks(stage, mount, model, rack)
    # The two approximate collision hulls extend past the coincident mating
    # planes. Keep the same flange/base pair exclusion as the mounted joint.
    interface_filter = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(mount["terminal_body_path"]))
    interface_filter.CreateFilteredPairsRel().AddTarget(mount["gripper_base_path"])
    report["mating_pair_exclusion"] = [mount["terminal_body_path"], mount["gripper_base_path"]]
    initialize_arm(stage, mount, model, initial, parked_gripper=locks.gripper_home)
    exit_tip = trace.radial_frame(trace.START+trace.SWING, trace.CLEARANCE)
    exit_flange = exit_tip @ np.linalg.inv(trace.FLANGE_TCP)
    trace.start_mounted(stage, model, locks, initial, expected_flange=exit_flange[:3, 3])
    locks.torch_home[:3, :3] = change.DOWN @ locks.flange_to_torch[:3, :3]
    sequence = trial.durations(route.duration)
    report.update(weld_report=args.weld_report.name, fixture=fixture, rack=rack, dt_sec=dt,
                  station=station, deck=deck, cradle=cradle, stage_origin_m=PIPE_BASE_XYZ_M,
                  initial_rad=initial.tolist(), durations_s=sequence, receiver_initial_rad=q2_start.tolist(),
                  scope="independent trial with open V supports, two FANUC arms, kinematic MiR carrier",
                  rotary_chuck_release_verified=False, wheel_physics_verified=False,
                  tool_pose_writes_during_test=False, inspection_verified=False)
    capture = move_camera = None
    if not args.headless or args.capture:
        from omni.kit.viewport.utility import get_active_viewport
        from fdw_sim.visualization.transfer_view import TransferCapture
        camera = UsdGeom.Camera.Define(stage, "/World/TubeCamera")
        camera.CreateFocalLengthAttr(24.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        camera_op = camera.AddTransformOp()

        def move_camera(phase, fraction, center, flange, carrier):
            eye, aim = trial.camera(phase, fraction, center, flange, carrier)
            camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim),
                                                   Gf.Vec3d(0, 0, 1)).GetInverse())

        move_camera("LEAVE_SEAM", 0., trace.TARGET, exit_flange[:3, 3], mobile_seat)
        viewport = get_active_viewport()
        viewport.camera_path = camera.GetPath()
        if args.capture:
            capture = TransferCapture(viewport, log.output.with_suffix(".frames"), dt, fps=24)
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
    pipe = art._simulation_view.create_rigid_body_view(fixture["block_path"])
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
    contact = ContactEvidence(fixture, setup["pad_paths"], context.get_stage_id(), dt,
                              PhysicsSchemaTools.intToSdfPath, ContactEventType.CONTACT_LOST)
    dock = change.RackContacts(rack, contact)
    subscription = interface.subscribe_contact_report_events(dock.callback)
    if subscription is None:
        raise RuntimeError("contact subscription unavailable")
    stepper = ManualPhysxStepper(interface,
        lambda: omni.physx.get_physx_interface().update_transformations(False, True),
        lambda: None,
        omni.timeline.get_timeline_interface().is_playing, stage_id=context.get_stage_id(), dt=dt)
    samples = report["samples"] = []
    start = time.monotonic()
    evidence = InspectionEvidence(dt, trace.TARGET, target)
    desired, desired2 = initial, q2_start
    open_rad = math.radians(4.)
    indices = np.array([0], np.int32)
    expected_carrier = mobile_seat.copy()
    expected_yaw = 0.
    for phase, duration in sequence.items():
        log.event("PHASE_STARTED", phase=phase)
        print("[INSPECT]", phase, flush=True)
        if phase in ("RELEASE_TORCH", "LOCK_GRIPPER"):
            trial.switch(locks, phase, samples, dt)
        if phase.endswith("_LIFT"):
            evidence.require_pick()
        if phase.endswith("_OPEN"):
            evidence.require_release()
        if phase == "TRANSPORT":
            evidence.require_departure()
        unloading = phase.startswith(("UNLOAD_", "INSPECT_")) or phase == "TO_INSPECTION"
        contact.pads = pads2 if unloading else setup["pad_paths"]
        count = round(duration/dt)
        for i in range(count):
            if not app.is_running():
                raise RuntimeError("viewer closed before test completed")
            u = (i+1)/count
            if phase == "TRANSPORT":
                x, y, expected_yaw = route.sample(u*duration)
                expected_carrier[:2] = np.array([x, y])-PIPE_BASE_XYZ_M[:2]
                target_pose = [*(expected_carrier/meters), 0., 0., math.sin(expected_yaw/2), math.cos(expected_yaw/2)]
                carrier.set_kinematic_targets(np.array([target_pose], np.float32), indices)
            if unloading:
                desired2, jaw = trial.command(paths, phase, u, desired2)
            else:
                desired, jaw = trial.command(paths, phase, u, desired)
            arm.set_dof_position_targets(np.array([desired], np.float32), indices)
            guard.hold(desired2)
            servo.command(open_rad if unloading else jaw)
            servo2.command(jaw if unloading else open_rad)
            dock.begin_step()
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
            obs = locks.observe(model, q)
            active = mount2 if unloading else mount
            tcp = _usd_rigid_matrix(UsdGeom.XformCache(), stage.GetPrimAtPath(active["tcp_candidate_path"]), meters)
            row = dict(phase=phase, time_s=stepper.steps*dt, center_m=center.tolist(),
                       axis=pipe_pose[:3, 1].tolist(), tcp_m=tcp[:3, 3].tolist(),
                       q_rad=q.tolist(), receiver_rad=q2.tolist(), cradle_m=vehicle.tolist(), yaw_rad=yaw,
                       pads_n=[forces["left"], forces["right"]], source_n=rails[:4], cradle_n=rails[4:8],
                       target_n=rails[8:], other_n=contact.unexpected_force_n, seat_gaps_m=dock.gaps, **obs)
            samples.append(row)
            trial.check_locks(row)
            if phase in trial.EXCHANGE:
                if (math.dist(center, trace.TARGET) > .002 or max(row["pads_n"]+rails[4:]) > .01):
                    raise RuntimeError("pipe moved or touched another body during exchange")
            else:
                predicted = (model2.predict(q2) if unloading else model.predict(q))[1]
                if not math.dist(predicted[:3, 3], row["tcp_m"]) < .002:
                    raise RuntimeError("gripper TCP feedback mismatch")
                evidence.update(row)
            if move_camera and stepper.steps % 5 == 0:
                show_carrier(base_pose)
                report["carrier_frames_checked"] = report.get("carrier_frames_checked", 0)+1
                move_camera(phase, u, center, obs["flange_m"], vehicle)
                app.update()
            if capture:
                capture.tick()
            if not args.headless and not args.capture:
                time.sleep(max(0., start+stepper.steps*dt-time.monotonic()))
        print(f"[INSPECT] {phase} center={center.round(5)} pads={np.round(row['pads_n'], 3)}", flush=True)
        log.event("PHASE_DONE", phase=phase, last=row)
    world.pause()
    report["physics"] = stepper.diagnostics()
    if capture:
        report["capture"] = capture.finish(app)
        if not report["capture"]["complete"] or report["carrier_frames_checked"] != report["capture"]["saved"]:
            raise RuntimeError("requested inspection transfer recording incomplete")
    report.update(evidence.result())
    report["simulated_reverse_tool_change_verified"] = True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--weld-report", type=Path, required=True)
    p.add_argument("--survey", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    args = p.parse_args()
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="inspection_transfer")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "extra_args": ["--/app/useFabricSceneDelegate=false"],
                         "disable_viewport_updates": args.headless and not args.capture})
    report = dict(status="FAILED", errors=[], hardware_lock_verified=False, welding_verified=False)
    try:
        try:
            run(app, args, log, report)
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = "FAILED"
            report["errors"].append(f"{type(exc).__name__}: {exc}")
            log.exception("inspection transfer", exc)
        log.save(report)
        print("[INSPECT] saved:", log.output, flush=True)
        print("[INSPECT]", report["status"], report["errors"], flush=True)
        expected = "PASSED_SIMULATED_INSPECTION_TRANSFER"
        return 0 if report["status"] == expected else 2
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
