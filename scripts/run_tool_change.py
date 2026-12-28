"""Clamp a seated tube and swap the Robotiq for a torch on a temporary Isaac stage."""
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
    from pxr import UsdShade
    from fdw_sim.visualization.pipe_lift import initialize_arm, build_experiment
    from fdw_sim.visualization.scene_builder import SceneBuilder, SceneConfig
    from fdw_sim.visualization.pipe_transfer import build_target, monitor_environment
    from fdw_sim.visualization import tool_change as change
    from fdw_sim.visualization.tool_change_evidence import require_clamp, evaluate_change, guard_tools
    from fdw_sim.visualization.tool_rack import build_rack
    from fdw_sim.visualization.weld_clamps import build_clamps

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
    paths = change.plan(model)
    initial = paths["CLAMP_CLOSE"][0]
    center = change.TARGET.copy()
    if args.transfer_report:
        previous = json.loads(args.transfer_report.read_text(encoding="utf-8"))
        initial, center = change.validate_transfer(previous, initial)
        report["transfer_report"] = args.transfer_report.name
    scene.add_ground_plane(size=12., center=(0., 0., -.85))
    bench = scene.add_cell_workbench("Weld", position=(.79, .65, -.85), size=(1.8, 1.8, .8))
    scene.add_pipe_base_plate("Weld", (-.79, -.65, .85))
    initialize_arm(stage, mount, model, initial)
    fixture = build_experiment(stage, center, .25, with_cradle=False)
    build_target(stage, bench, fixture)
    monitor_environment(stage, mount, fixture)
    clamps = build_clamps(stage, change.TARGET, UsdShade.Material.Get(stage, "/World/TestMaterial"))
    fixture.update(support_paths=clamps["pad_paths"], support_path=clamps["root_path"])
    drives = [UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(p), "linear").GetTargetPositionAttr()
              for p in clamps["joint_paths"]]
    rack = build_rack(stage, change.GRIPPER, change.TORCH, mount["gripper_base_path"])
    locks = change.ToolLocks(stage, mount, model, rack)
    report.update(fixture=fixture, clamps=clamps, rack=rack, dt_sec=dt,
                  target_m=change.TARGET.tolist(), initial_rad=initial.tolist(),
                  scope="independent reseated pipe and simulated fixed-joint coupling",
                  constraints={k: str(v.GetPath()) for k, v in locks.joints.items()},
                  tool_pose_writes_during_test=False, sequence=change.PHASES)
    capture = move_camera = None
    if not args.headless or args.capture:
        from omni.kit.viewport.utility import get_active_viewport
        from fdw_sim.visualization.transfer_view import TransferCapture
        camera = UsdGeom.Camera.Define(stage, "/World/TubeCamera")
        camera.CreateFocalLengthAttr(24.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        camera_op = camera.AddTransformOp()

        def move_camera(t):
            eye, aim = change.camera_view(t)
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
        app.update if args.capture or not args.headless else lambda: None,
        omni.timeline.get_timeline_interface().is_playing, stage_id=context.get_stage_id(), dt=dt)
    samples = report["samples"] = []
    start = time.monotonic()
    for phase in change.PHASES:
        log.event("PHASE_STARTED", phase=phase)
        print("[CHANGE]", phase, flush=True)
        if phase in change.SWITCH:
            locks.switch(phase, samples, dt)
            log.event("LOCK_TRANSFER", phase=phase, locks=locks.state())
        count = round(change.DURATIONS[phase]/dt)
        for i in range(count):
            if not app.is_running():
                raise RuntimeError("viewer closed before test completed")
            desired, fraction = change.command(paths, phase, (i+1)/count)
            if move_camera:
                move_camera((stepper.steps+1)*dt)
            if phase == "CLAMP_CLOSE":
                for drive in drives:
                    if not drive.Set(fraction*clamps["nominal_command_m"]/meters):
                        raise RuntimeError("failed to drive clamp")
            arm.set_dof_position_targets(np.array([desired], np.float32), np.array([0], np.int32))
            servo.command(math.radians(4.))
            dock.begin_step()
            stepper.step()
            if capture:
                capture.tick()
            q = np.array(arm.get_dof_positions()[0], float)
            if (not np.isfinite(q).all() or np.any(q < model.limits[:, 0]-.001)
                    or np.any(q > model.limits[:, 1]+.001) or np.max(np.abs(desired-q)) > .03):
                raise RuntimeError("arm limits or tracking error exceeded")
            transform = np.asarray(pipe.get_transforms(), dtype=float)[0]
            quat = transform[3:]
            if not math.isclose(float(quat @ quat), 1., abs_tol=1e-4):
                raise ValueError("invalid pipe rotation feedback")
            pos = transform[:3]*meters
            axis = np.asarray(Gf.Quatd(quat[3], Gf.Vec3d(*quat[:3])).Transform(Gf.Vec3d(0, 1, 0)))
            forces = contact.read()
            rails = list(contact.support_forces.values())
            row = locks.observe(model, q, clamps)
            body_xyz = np.asarray(torch.get_transforms()[0, :3], dtype=float)*meters
            if not np.linalg.norm(body_xyz-row["torch_xyz_m"]) < .0001:
                raise RuntimeError("torch display and dynamic body positions disagree")
            row.update(phase=phase, time_s=stepper.steps*dt, center_m=pos.tolist(), axis=axis.tolist(),
                       q_rad=q.tolist(), finger_rad=float(art.get_joint_positions()[index]),
                       torch_body_m=body_xyz.tolist(),
                       clamp_n=rails[:4], jig_n=rails[4:], seat_gaps_m=dock.gaps,
                       other_n=contact.unexpected_force_n+forces["left"]+forces["right"])
            samples.append(row)
            guard_tools(row)
            if phase != "CLAMP_CLOSE" and not np.all(np.abs(np.array(row["clamp_stroke_m"])-clamps["travel_m"]) < .002):
                raise RuntimeError("clamp stroke out of range")
            if phase not in ("CLAMP_CLOSE", "CLAMP_HOLD") and i % 12 == 0:
                require_clamp(samples, change.TARGET, dt)
            if not args.headless:
                time.sleep(max(0., start+stepper.steps*dt-time.monotonic()))
        if phase == "CLAMP_HOLD":
            require_clamp(samples, change.TARGET, dt)
        print("[CHANGE]", phase, "stroke mm", np.round(np.array(row["clamp_stroke_m"])*1000, 2),
              "N", np.round(rails, 2), "torch rise", row["torch_rise_m"], flush=True)
        log.event("PHASE_DONE", phase=phase, last=samples[-1])
    world.pause()
    report["physics"] = stepper.diagnostics()
    if capture:
        report["capture"] = capture.finish(app)
        if not report["capture"]["complete"]:
            raise RuntimeError("requested tool change recording incomplete")
    report.update(evaluate_change(samples, change.TARGET, dt))
    fixture["clamping_verified"] = report["simulated_clamp_verified"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--transfer-report", type=Path, help="start from a matching measured pipe transfer")
    p.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    args = p.parse_args()
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="tool_change")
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
            log.exception("tool change trial", exc)
        log.save(report)
        print("[CHANGE] saved:", log.output, flush=True)
        print("[CHANGE]", report["status"], report["errors"], flush=True)
        expected = "PASSED_SIMULATED_TOOL_CHANGE"
        return 0 if report["status"] == expected else 2
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
