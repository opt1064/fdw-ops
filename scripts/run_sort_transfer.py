"""Pick three free inspected pipes with a FANUC and route each by its measured verdict."""
import argparse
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
    from fdw_sim.cells.inspection.sort_release import load_orders
    from fdw_sim.visualization.pipe_lift import initialize_arm
    from fdw_sim.visualization.pipe_transfer import monitor_environment, command
    from fdw_sim.visualization.sort_transfer import build_cell, plan, camera, SEAT
    from fdw_sim.visualization.inspection_bench import BASE_WORLD_M
    from fdw_sim.visualization.sort_evidence import SortEvidence
    from fdw_sim.visualization.weld_trace import body_pose
    from fdw_sim.visualization.lula_model_validation import _pose_error

    orders = load_orders(args.bead_report)
    print("[SORT] optical evidence verified", [(o["part_id"], o["rack"]) for o in orders], flush=True)
    report.update(bead_report=args.bead_report.name, orders=orders, samples=[], fanuc_base_world_m=BASE_WORLD_M,
                  scope="Three dynamic pipes on an inspection table, one robot and three output racks",
                  stage_axes="local +X north, +Y west, +Z up", pipe_attachment=False,
                  pipe_pose_writes_during_test=False, physical_shipping_verified=False, automatic_rework=False)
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
    audit = SortEvidence(orders, dt)
    fixtures, racks = build_cell(stage, orders)
    report.update(dt_sec=dt, fixtures=fixtures, racks=racks, sequence=audit.sequence)
    report["model"] = model.diagnostics()
    paths = plan(model, orders)
    initial = paths[0]["APPROACH_OPEN"][0]
    initialize_arm(stage, mount, model, initial)
    monitor_environment(stage, mount, fixtures[0])
    report["initial_rad"] = initial.tolist()
    capture = move_camera = hud = None
    if not args.headless or args.capture:
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport
        from fdw_sim.visualization.transfer_view import TransferCapture
        view = UsdGeom.Camera.Define(stage, "/World/SortCamera")
        view.CreateFocalLengthAttr(23.)
        view.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        camera_op = view.AddTransformOp()

        def move_camera(phase, u, pos):
            eye, aim = camera(phase, u, pos)
            camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim),
                                                   Gf.Vec3d(0, 0, 1)).GetInverse())

        move_camera("APPROACH_OPEN", 0., SEAT)
        viewport = get_active_viewport()
        viewport.camera_path = view.GetPath()
        if args.capture:
            capture = TransferCapture(viewport, log.output.with_suffix(".frames"), dt, fps=24)
        if not args.headless:
            window = ui.Window("FDW  |  Pipe sorting", width=615, height=155)
            window.position_x, window.position_y = 53, 632
            with window.frame:
                with ui.VStack():
                    hud = ui.Label("Checking rack assignments", style={"font_size": 22})
                    status = ui.Label("Waiting for pickup", style={"font_size": 18})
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
    print("[SORT] measured initial joints deg", np.rad2deg(arm.start), flush=True)
    if np.max(np.abs(arm.start-initial)) > .01:
        raise RuntimeError("live initial pose differs from the planned grasp posture")
    report["drives"] = art.configure_primary_damping(index, 10.)
    servo = PrimaryPositionServo(lambda: art.get_joint_positions()[index],
                                 lambda q: art.set_primary_target(q, index), setup["limit_rad"], dt)
    pipes, contacts = [], []
    for fixture in fixtures:
        pipe = art._simulation_view.create_rigid_body_view(fixture["block_path"])
        if pipe.count != 1 or not math.isclose(float(pipe.get_masses().flat[0])*fixture["kilograms_per_unit"],
                                                 .25, rel_tol=1e-4):
            raise ValueError("live pipe mass or body count mismatch")
        pipes.append(pipe)
        contacts.append(ContactEvidence(fixture, setup["pad_paths"], context.get_stage_id(), dt,
                                         PhysicsSchemaTools.intToSdfPath, ContactEventType.CONTACT_LOST))
    gravity = UsdPhysics.Scene.Get(stage, scene_path).GetGravityMagnitudeAttr().Get()
    if not math.isclose(gravity*meters, 9.81, abs_tol=.001):
        raise RuntimeError("unexpected gravity")

    def receive(headers, data):
        # Only the first observer checks the general robot/environment pairs.
        # Every pair involving a tube goes to that tube's own pad/rail checks.
        try:
            for h in headers:
                pair = (str(PhysicsSchemaTools.intToSdfPath(h.collider0)),
                        str(PhysicsSchemaTools.intToSdfPath(h.collider1)))
                owners = [c for c in contacts if c.fixture["block_path"] in pair]
                for observer in owners or contacts[:1]:
                    observer.callback([h], data)
        except Exception as exc:
            contacts[0].error = str(exc)

    subscription = interface.subscribe_contact_report_events(receive)
    if subscription is None:
        raise RuntimeError("no PhysX contact stream")
    stepper = ManualPhysxStepper(interface,
        lambda: omni.physx.get_physx_interface().update_transformations(False, True),
        lambda: None, omni.timeline.get_timeline_interface().is_playing,
        stage_id=context.get_stage_id(), dt=dt)
    start = time.monotonic()
    for i, phase, count in audit.sequence:
        order = orders[i]
        label = f"{order['part_id']}    {order['verdict']}   ->   {order['rack']}"
        log.event("PHASE_STARTED", phase=phase, index=i, part_id=order["part_id"], rack=order["rack"])
        print("[SORT]", label, phase, flush=True)
        if hud is not None:
            hud.text = label
            status.text = f"{phase}     |     Seated on racks    {len(audit.receipts)} / 3"
        for tick in range(count):
            if not app.is_running():
                raise RuntimeError("viewer closed before test completed")
            u = (tick+1)/count
            if phase == "RETURN_OPEN":
                desired, grip = command({"RETRACT_OPEN": paths[i][phase]}, "RETRACT_OPEN", u)
            else:
                desired, grip = command(paths[i], phase, u)
            arm.hold(desired)
            servo.command(grip)
            for sensor in contacts:
                sensor.begin_step()
            stepper.step()
            feedback = art.get_joint_positions()
            q = feedback[arm.indices]
            if (not np.isfinite(feedback).all() or np.any(q < model.limits[:, 0]-.001)
                    or np.any(q > model.limits[:, 1]+.001) or np.max(np.abs(desired-q)) > .03):
                raise RuntimeError("arm limits or feedback mismatch")
            obs = mount_frame_observation(stage, mount)
            tcp = np.array(obs["tcp_candidate_world_matrix_m"])
            fk = _pose_error(tcp, model.predict(q)[1])
            for error in (fk, obs["flange_to_base_error"]):
                if error["position_error_m"] > .002 or error["orientation_error_rad"] > .01:
                    raise RuntimeError(f"mount or FK mismatch {error}")
            row = dict(index=i, phase=phase, time_s=stepper.steps*dt, q_rad=q.tolist(), pipes=[],
                       finger_rad=float(feedback[index]), tcp_m=tcp[:3, 3].tolist(),
                       fk_error_m=fk["position_error_m"], mount_error_m=obs["flange_to_base_error"]["position_error_m"])
            for k, sensor in enumerate(contacts):
                pose = body_pose(pipes[k].get_transforms()[0], meters)
                forces = sensor.read()
                rails = list(sensor.support_forces.values())
                row["pipes"].append(dict(part_id=orders[k]["part_id"], center_m=pose[:3, 3].tolist(),
                    axis=pose[:3, 1].tolist(), pads_n=[forces["left"], forces["right"]],
                    source_n=rails[:4], target_n=rails[4:], other_n=sensor.unexpected_force_n))
            report["samples"].append(row)
            audit.update(row)
            if move_camera and stepper.steps % 5 == 0:
                move_camera(phase, u, np.asarray(row["pipes"][i]["center_m"]))
                app.update()
            if capture:
                capture.tick()
            if not args.headless and not args.capture:
                time.sleep(max(0., start+stepper.steps*dt-time.monotonic()))
        log.event("PHASE_DONE", index=i, phase=phase, last=row)
        p = row["pipes"][i]
        print("[SORT]", phase, np.round(p["center_m"], 6), "pads", np.round(p["pads_n"], 3),
              "rack", np.round(p["target_n"], 3), flush=True)
    world.pause()
    report["physics"] = stepper.diagnostics()
    result = audit.finish()
    if capture:
        report["capture"] = capture.finish(app)
        if not report["capture"]["complete"]:
            raise RuntimeError("sort recording incomplete")
    report.update(result, status="PASSED_SIMULATED_SORT_TRANSFER")
    if hud is not None:
        hud.text = "3 / 3    Seated and released"
        status.text = "\n".join(f"{r['part_id']}    {r['verdict']}    {r['rack']}" for r in audit.receipts)
        until = time.monotonic()+7.
        while app.is_running() and time.monotonic() < until:
            app.update()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--capture", action="store_true")
    p.add_argument("--bead-report", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    args = p.parse_args()
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="sort_transfer")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "extra_args": ["--/app/useFabricSceneDelegate=false"],
                         "disable_viewport_updates": args.headless and not args.capture})
    report = dict(status="FAILED", errors=[], simulated_sort_verified=False)
    code = 2
    try:
        try:
            run(app, args, log, report)
        except (Exception, KeyboardInterrupt) as exc:
            report.update(status="FAILED", simulated_sort_verified=False)
            report["errors"].append(f"{type(exc).__name__}: {exc}")
            log.exception("sort transfer", exc)
        log.save(report)
        print("[SORT] saved:", log.output, flush=True)
        print("[SORT]", report["status"], report["errors"], flush=True)
        if report["status"] == "PASSED_SIMULATED_SORT_TRANSFER":
            code = 0
        return code
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    raise SystemExit(main())
