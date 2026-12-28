"""Lift a free pipe at the west dock or transfer it to the welding jig in Isaac Sim."""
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
    from fdw_sim.visualization.gripper_mount_test import mount_fanuc_gripper, mount_frame_observation, StationaryArmGuard
    from fdw_sim.visualization.mounted_arm_motion_test import UsdMountedArmModel
    from fdw_sim.visualization.tool_diagnostics import load_tool_configuration
    from fdw_sim.visualization.gripper_motion_test import (
        inspect_motion_prerequisites, bind_live_gripper, compose_gripper_experiment,
        ensure_physx_attachment, NativeGripperArticulation, ManualPhysxStepper, PrimaryPositionServo)
    from fdw_sim.visualization.physical_grasp_test import ContactEvidence
    from fdw_sim.visualization.pipe_lift import (
        initialize_arm, build_experiment, seated_center, vertical_path, targets,
        PHASES, MOTION_SEQUENCE, DURATIONS, LIFT_M, PIPE_DOCK_XY_M, PIPE_BASE_XYZ_M, TCP_Z_M)
    from fdw_sim.visualization.grasp_transfer_test import gripper_collision_world_points
    from fdw_sim.visualization.pipe_fixture import BASE_SIZE_M
    from fdw_sim.visualization.pipe_lift_evidence import PipeLiftEvidence
    from fdw_sim.visualization.scene_builder import SceneBuilder, SceneConfig
    from fdw_sim.visualization.lula_model_validation import _pose_error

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
    dock = np.array([*PIPE_DOCK_XY_M, 0.]) - PIPE_BASE_XYZ_M
    if not scene.add_amr_usd("Docked", "mir100", tuple(dock)):
        raise RuntimeError("the MiR100 asset is required")
    deck = scene.get_amr_deck("Docked", "mir100")
    if deck["centered_radius_m"] < math.hypot(*BASE_SIZE_M[:2])/2:
        raise ValueError("MiR deck cannot support the cradle through the configured turns")
    center = seated_center(deck["height_m"])
    if args.dock_report:
        from fdw_sim.visualization.pipe_dock_check import compare_dock
        rows = json.loads(args.dock_report.read_text(encoding="utf-8"))
        report["dock_check"] = compare_dock(rows, deck["height_m"])
        report["dock_report"] = args.dock_report.name
    scene.add_ground_plane(size=12., center=(0., 0., dock[2]))
    bench = scene.add_cell_workbench("Weld", position=(.79, .65, dock[2]), size=(1.8, 1.8, .8))
    scene.add_pipe_base_plate("Weld", (-.79, -.65, .85))
    if args.transfer:
        from fdw_sim.visualization import pipe_transfer as transfer
        from fdw_sim.visualization.pipe_transfer_evidence import PipeTransferEvidence
        if args.dock_report:
            report["destination_check"] = transfer.check_destination(rows)
        path = transfer.plan_transfer(model, center)
        initial = path["APPROACH_OPEN"][0]
        motion, durations, command = transfer.PHASES, transfer.DURATIONS, transfer.command
        plan = {k: v.tolist() for k, v in path.items()}
    else:
        path = vertical_path(model.joints, model.base_world, model.terminal_to_flange @ model.flange_to_tcp,
                             model.limits, center)
        initial = path[-1]
        motion, durations, command = MOTION_SEQUENCE, DURATIONS, targets
        plan = path.tolist()
    initialize_arm(stage, mount, model, initial)
    fixture = build_experiment(stage, center, args.mass_kg)
    if args.transfer:
        transfer.build_target(stage, bench, fixture)
        transfer.monitor_environment(stage, mount, fixture)
    report.update(fixture=fixture, deck=deck, fanuc_base_world_m=PIPE_BASE_XYZ_M,
                  dock_xy_m=PIPE_DOCK_XY_M, seated_center_relative_to_base_m=center.tolist(),
                  tcp_z_offset_m=TCP_Z_M, joint_path_rad=plan, dt_sec=dt,
                  arm_start="initialized 100 mm above grasp before simulation", sequence=motion,
                  visual_context="stationary MiR and workbench, static cradle collisions",
                  simulated_stationary_transfer_verified=False,
                  physical_handoff_verified=False, tcp_calibration_verified=False)
    capture = move_camera = None
    if not args.headless or args.capture:
        from omni.kit.viewport.utility import get_active_viewport
        from fdw_sim.visualization.transfer_view import TransferCapture
        camera = UsdGeom.Camera.Define(stage, "/World/TubeCamera")
        camera.CreateFocalLengthAttr(24.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        camera_op = camera.AddTransformOp()

        def move_camera(t):
            eye, aim = (transfer.camera_view(center, t) if args.transfer else
                        (center+[-.805, -.52, .135], center+[0., 0., .040]))
            camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim),
                                                   Gf.Vec3d(0, 0, 1)).GetInverse())

        move_camera(0.)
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
        prepare_attachment=attach, articulation_path=mount["arm_articulation_path"])
    stage.SetEditTarget(stage.GetRootLayer())
    report["binding"] = binding
    index = binding["commanded_joint_index"]
    arm = StationaryArmGuard(art._view)
    print("[PIPE] measured initial joints deg", np.rad2deg(arm.start), flush=True)
    if np.max(np.abs(arm.start-initial)) > .01:
        raise RuntimeError("live initial pose differs from the planned grasp posture")
    report["drives"] = art.configure_primary_damping(index, 10.)
    servo = PrimaryPositionServo(lambda: art.get_joint_positions()[index],
                                 lambda q: art.set_primary_target(q, index), setup["limit_rad"], dt)
    pipe = art._simulation_view.create_rigid_body_view(fixture["block_path"])
    if pipe.count != 1 or not math.isclose(float(pipe.get_masses().flat[0])*fixture["kilograms_per_unit"],
                                             args.mass_kg, rel_tol=1e-4):
        raise ValueError("live pipe mass or body count mismatch")
    gravity = UsdPhysics.Scene.Get(stage, scene_path).GetGravityMagnitudeAttr().Get()
    if not math.isclose(gravity*meters, 9.81, abs_tol=.001):
        raise RuntimeError("unexpected gravity")
    contact = ContactEvidence(fixture, setup["pad_paths"], context.get_stage_id(), dt,
                              PhysicsSchemaTools.intToSdfPath, ContactEventType.CONTACT_LOST)
    subscription = interface.subscribe_contact_report_events(contact.callback)
    if subscription is None:
        raise RuntimeError("contact subscription unavailable")
    stepper = ManualPhysxStepper(interface,
        lambda: omni.physx.get_physx_interface().update_transformations(False, True),
        app.update if args.capture or not args.headless else lambda: None,
        omni.timeline.get_timeline_interface().is_playing, stage_id=context.get_stage_id(), dt=dt)
    dims = (dt, args.mass_kg, fixture["cradle"]["pipe_radius_m"], fixture["cradle"]["pipe_length_m"])
    judge = (PipeTransferEvidence(*dims, center, transfer.TARGET, transfer.TRAVEL_Z)
             if args.transfer else PipeLiftEvidence(*dims, LIFT_M))
    samples = report["samples"] = []
    start = time.monotonic()
    report["clearance_m"] = {}
    report["saddle_forces_n"] = {}
    for phase in motion:
        if args.transfer and phase == "OPEN_RELEASE":
            judge.require_setdown()
            report["jig_support_before_open"] = True
        log.event("PHASE_STARTED", phase=phase)
        print("[PIPE]", phase, flush=True)
        count = round(durations[phase]/dt)
        for i in range(count):
            if not app.is_running():
                raise RuntimeError("viewer closed before test completed")
            desired, grip = command(path, phase, (i+1)/count)
            if args.transfer and move_camera:
                move_camera((stepper.steps+1)*dt)
            arm.hold(desired)
            servo.command(grip)
            contact.begin_step()
            stepper.step()
            if capture:
                capture.tick()
            feedback = art.get_joint_positions()
            q = feedback[arm.indices]
            if (not np.isfinite(feedback).all() or np.any(q < model.limits[:, 0]-.001) or np.any(q > model.limits[:, 1]+.001)
                    or np.max(np.abs(desired-q)) > .03):
                raise RuntimeError("arm limits or tracking error exceeded")
            obs = mount_frame_observation(stage, mount)
            tcp = np.array(obs["tcp_candidate_world_matrix_m"])
            fk = _pose_error(tcp, model.predict(q)[1])
            for error in (fk, obs["flange_to_base_error"]):
                if error["position_error_m"] > .002 or error["orientation_error_rad"] > .01:
                    raise RuntimeError(f"mount or FK mismatch {error}")
            transform = np.asarray(pipe.get_transforms(), dtype=float)[0]
            quat = transform[3:]
            if not math.isclose(float(quat @ quat), 1., abs_tol=1e-4):
                raise ValueError("invalid pipe rotation feedback")
            pos = transform[:3]*meters
            axis = np.asarray(Gf.Quatd(quat[3], Gf.Vec3d(*quat[:3])).Transform(Gf.Vec3d(0, 1, 0)))
            forces = contact.read()
            rails = list(contact.support_forces.values())
            if args.transfer:
                judge.update(phase, pos, axis, tcp[:3, 3], forces["left"], forces["right"],
                             rails[:4], rails[4:], contact.unexpected_force_n)
            elif phase in PHASES:
                judge.update(phase, pos, axis, tcp[:3, 3], forces["left"], forces["right"],
                             forces["support"], contact.unexpected_force_n)
            if phase in ("APPROACH_OPEN", "RETRACT_OPEN"):
                seat = transfer.TARGET if args.transfer and phase == "RETRACT_OPEN" else center
                if (not np.linalg.norm(pos-seat) < .003 or
                        max(forces["left"], forces["right"], contact.unexpected_force_n) > .01):
                    raise ValueError(f"{phase}: pipe disturbed during open traverse")
                if (phase == "APPROACH_OPEN" and i == 0) or (phase == "RETRACT_OPEN" and i == count-1):
                    points, _ = gripper_collision_world_points(stage, mount)
                    top = pos[2]+fixture["cradle"]["pipe_radius_m"]+abs(axis[2])*fixture["cradle"]["pipe_length_m"]/2
                    clearance = float(points[:, 2].min()-top)
                    report["clearance_m"][phase] = clearance
                    if not clearance > .005:
                        raise ValueError(f"{phase}: insufficient gripper clearance {clearance}")
            if judge.errors:
                raise ValueError(judge.errors)
            samples.append(dict(phase=phase, time_s=stepper.steps*dt, center_m=pos.tolist(),
                                axis=axis.tolist(), tcp_m=tcp[:3, 3].tolist(), q_rad=q.tolist(),
                                finger_rad=float(feedback[index]), forces_n=forces, other_n=contact.unexpected_force_n,
                                rail_forces_n=rails,
                                fk_error_m=fk["position_error_m"], mount_error_m=obs["flange_to_base_error"]["position_error_m"]))
            if not args.headless:
                time.sleep(max(0., start+stepper.steps*dt-time.monotonic()))
        if phase in ("SETTLE_ON_SUPPORT", "REST_ON_SUPPORT", "REST_ON_JIG", "RETRACT_OPEN"):
            rails = np.mean([s["rail_forces_n"] for s in samples[-round(.5/dt):]], axis=0)
            pair = (rails[:4] if phase == "SETTLE_ON_SUPPORT" else rails[-4:]).reshape(2, 2).sum(axis=1)
            report["saddle_forces_n"][phase] = pair.tolist()
            if not np.all(pair > .01):
                raise ValueError(f"{phase}: missing support on one or both V saddles")
        print(f"[PIPE] {phase} end z={pos[2]:.6f} TCP={tcp[2,3]:.6f} "
              f"finger={math.degrees(feedback[index]):.2f} forces={forces}", flush=True)
        log.event("PHASE_DONE", phase=phase, last=samples[-1])
    world.pause()
    report.update(judge.result())
    report["physics"] = stepper.diagnostics()
    if capture:
        report["capture"] = capture.finish(app)
        if not report["capture"]["complete"]:
            raise RuntimeError("requested pipe recording incomplete")
    if args.transfer:
        report["simulated_stationary_transfer_verified"] = report["status"] == "PASSED_SIMULATED_PIPE_TRANSFER"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--transfer", action="store_true", help="place on the physical V jig at the welding bench")
    p.add_argument("--dock-report", type=Path, help="require three matching --pipe-handoff observations")
    p.add_argument("--mass-kg", type=float, default=.25)
    p.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    args = p.parse_args()
    if not 0 < args.mass_kg <= 1.:
        p.error("choose a positive synthetic pipe mass up to 1 kg")
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="pipe_transfer" if args.transfer else "pipe_lift")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "extra_args": ["--/app/useFabricSceneDelegate=false"],
                         "disable_viewport_updates": args.headless and not args.capture})
    report = dict(status="FAILED", errors=[], physical_handoff_verified=False)
    try:
        try:
            run(app, args, log, report)
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = "FAILED"
            report["errors"].append(f"{type(exc).__name__}: {exc}")
            log.exception("pipe experiment", exc)
        log.save(report)
        print("[PIPE] saved:", log.output, flush=True)
        print("[PIPE]", report["status"], report["errors"], flush=True)
        expected = "PASSED_SIMULATED_PIPE_TRANSFER" if args.transfer else "PASSED_SIMULATED_PIPE_LIFT"
        return 0 if report["status"] == expected else 2
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
