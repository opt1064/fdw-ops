"""Trace a circumferential test seam with measured torch and powered positioner feedback."""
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
    from fdw_sim.visualization.weld_positioner import build_positioner, drive_positioner
    from fdw_sim.visualization.weld_evidence import gate_arc, evaluate_weld
    from fdw_sim.visualization.weld_effects import WeldEffects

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
    paths = trace.plan(model)
    initial = paths["CLEAR_RACK"][0]
    if args.change_report:
        previous = json.loads(args.change_report.read_text(encoding="utf-8"))
        initial = trace.validate_change(previous, initial)
        report["change_report"] = args.change_report.name
    scene.add_ground_plane(size=12., center=(0., 0., -.85))
    bench = scene.add_cell_workbench("Weld", position=(.79, .65, -.85), size=(1.8, 1.8, .8),
                                     color=(.047, .063, .080))
    scene.add_pipe_base_plate("Weld", (-.79, -.65, .85))
    stage.RemovePrim(bench+"/InputBuffer")
    for name in ("Workbench", "OutputBuffer", "FanucBasePlate"):
        UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(bench+"/"+name))
    fixture = build_experiment(stage, trace.TARGET, .25, with_cradle=False)
    UsdGeom.Mesh.Get(stage, fixture["block_path"]).GetDisplayColorAttr().Set([Gf.Vec3f(.058, .24, .30)])
    positioner = build_positioner(stage, fixture, trace.TARGET)
    fixture.update(support_path=positioner["root_path"], support_paths=[])
    monitor_environment(stage, mount, fixture)
    rack = build_rack(stage, change.GRIPPER, change.TORCH, mount["gripper_base_path"])
    locks = change.ToolLocks(stage, mount, model, rack)
    initialize_arm(stage, mount, model, initial, parked_gripper=locks.gripper_home)
    trace.start_mounted(stage, model, locks, initial)
    fx = WeldEffects(stage, dt)
    report.update(fixture=fixture, rack=rack, dt_sec=dt, positioner=positioner,
                  initial_rad=initial.tolist(), sequence=trace.PHASES,
                  flange_to_tcp=trace.FLANGE_TCP.tolist(), target_m=trace.TARGET.tolist(),
                  scope="independent rotary fixture, measured dry run and visual arc only",
                  tool_pose_writes_during_test=False, physical_chuck_grip_verified=False)
    capture = move_camera = None
    if not args.headless or args.capture:
        from omni.kit.viewport.utility import get_active_viewport
        from fdw_sim.visualization.transfer_view import TransferCapture
        camera = UsdGeom.Camera.Define(stage, "/World/TubeCamera")
        camera.CreateFocalLengthAttr(24.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        camera_op = camera.AddTransformOp()

        def move_camera(t):
            eye, aim = trace.camera_view(t)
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
    spin = 0.
    for phase in trace.PHASES:
        log.event("PHASE_STARTED", phase=phase)
        print("[WELD]", phase, flush=True)
        count = round(trace.DURATIONS[phase]/dt)
        for i in range(count):
            if not app.is_running():
                raise RuntimeError("viewer closed before test completed")
            desired, angle, velocity, material = trace.command(paths, phase, (i+1)*dt)
            drive_positioner(stage, positioner, angle-velocity*dt, velocity)
            arm.set_dof_position_targets(np.array([desired], np.float32), np.array([0], np.int32))
            servo.command(math.radians(4.))
            dock.begin_step()
            stepper.step()
            q = np.array(arm.get_dof_positions()[0], float)
            if (not np.isfinite(q).all() or np.any(q < model.limits[:, 0]-.001)
                    or np.any(q > model.limits[:, 1]+.001) or np.max(np.abs(desired-q)) > .03):
                raise RuntimeError("arm limits or tracking error exceeded")
            forces = contact.read()
            if (max(forces["left"], forces["right"], contact.unexpected_force_n) > .01
                    or any(not -.0005 <= dock.gaps.get("Gripper_"+s, math.inf) <= .0005
                           for s in ("Front", "Rear"))):
                raise RuntimeError("unexpected pipe contact or unseated gripper")
            pipe_pose = trace.body_pose(pipe.get_transforms()[0], meters)
            tool_pose = trace.body_pose(torch.get_transforms()[0], meters)
            spin += math.remainder(math.atan2(pipe_pose[0, 2], pipe_pose[2, 2])-spin, math.tau)
            obs = locks.observe(model, q)
            row = trace.observe_tip(model, q, obs, tool_pose)
            row.update(phase=phase, time_s=stepper.steps*dt, pipe_pose=pipe_pose.tolist(),
                       q_rad=q.tolist(), fixture_rad=spin, desired_fixture_rad=angle,
                       desired_angle_rad=material, arc=False)
            samples.append(row)
            if abs(spin-angle) > math.radians(1.) or np.linalg.norm(pipe_pose[:3, 3]-trace.TARGET) > .002:
                raise RuntimeError("spindle tracking failure")
            if phase == "WELD":
                row.update(gate_arc(row))
                fx.update(row["tcp_m"], row["surface_m"], row["normal"], pipe_pose, True)
            else:
                fx.update(None, None, None, pipe_pose, False)
            row["arc"] = fx.active
            if move_camera:
                move_camera(stepper.steps*dt)
                app.update()
            if capture:
                capture.tick()
            if not args.headless:
                time.sleep(max(0., start+stepper.steps*dt-time.monotonic()))
        print(f"[WELD] {phase} spindle={math.degrees(spin):.3f} tip={np.round(row['tcp_m'], 5)}", flush=True)
        log.event("PHASE_DONE", phase=phase, last=row)
    world.pause()
    report["physics"] = stepper.diagnostics()
    report["visual_bead_samples"] = fx.bead_count
    if capture:
        report["capture"] = capture.finish(app)
        if not report["capture"]["complete"]:
            raise RuntimeError("requested weld recording incomplete")
    report["max_fk_tcp_error_m"] = max(r["fk_tcp_error_m"] for r in samples)
    report["max_display_error_m"] = max(r["display_error_m"] for r in samples)
    report.update(evaluate_weld(samples, dt))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--change-report", type=Path, help="start from a successful measured tool exchange")
    p.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    args = p.parse_args()
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="weld_trace")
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
            log.exception("weld trace", exc)
        log.save(report)
        print("[WELD] saved:", log.output, flush=True)
        print("[WELD]", report["status"], report["errors"], flush=True)
        expected = "PASSED_SIMULATED_WELD_TRACE"
        return 0 if report["status"] == expected else 2
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
