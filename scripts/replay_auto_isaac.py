"""Re-time prior joint observations and animate a NEW two-AMR schedule in Isaac.

This is a visual replay only. Do not start the timeline or advance PhysX.
"""
import argparse
import json
import traceback
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def render(app, args):
    import numpy as np
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
    from pxr import Gf, Usd, UsdPhysics, UsdShade, UsdGeom
    from fdw_sim.visualization.line_welding import _Arc
    from fdw_sim.visualization import line_supply, multi_supply, tool_change, pipe_lift
    from fdw_sim.visualization import inspection_transfer, inspection_bench, parallel_fleet
    from fdw_sim.visualization import multi_motion, pipe_transfer, weld_clamps, tool_rack
    from fdw_sim.visualization.auto_replay import Replay
    from fdw_sim.visualization.robot_loader import get_isaac_assets_root, resolve_robot_usd_path, ROBOT_CATALOG
    from fdw_sim.visualization.robot_model_export import _usd_rigid_matrix
    from fdw_sim.visualization.gripper_motion_test import inspect_motion_prerequisites, compose_gripper_experiment
    from fdw_sim.visualization.gripper_mount_test import mount_fanuc_gripper
    from fdw_sim.visualization.mounted_arm_motion_test import UsdMountedArmModel, _rotation
    from fdw_sim.visualization.inspection_receiver import build_receiver
    from fdw_sim.visualization.scene_builder import SceneBuilder, SceneConfig
    from fdw_sim.visualization.transfer_view import _finished_png

    report = json.loads(args.report.read_text(encoding="utf-8"))
    replay = Replay(report, args.source)
    ref = replay.source
    initial = replay.state(0.)
    sequence = report["sequence"]
    print("[REPLAY] schedules loaded")
    src = (get_isaac_assets_root().rstrip("/")+
           "/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd")
    context = omni.usd.get_context()
    if not context.open_stage(src):
        raise RuntimeError("missing gripper")
    for _ in range(3):
        app.update()
    original = context.get_stage()
    setup = inspect_motion_prerequisites(original)
    meters = UsdGeom.GetStageMetersPerUnit(original)
    identifier = original.GetRootLayer().identifier
    default = original.GetDefaultPrim().GetPath()
    if not context.new_stage():
        raise RuntimeError("expected fresh replay stage")
    stage = context.get_stage()
    compose_gripper_experiment(stage, identifier, meters=meters, up_axis="Z", default_prim_path=default)
    robot = resolve_robot_usd_path(ROBOT_CATALOG["fanuc_crx10ia"])
    mount = mount_fanuc_gripper(stage, robot, setup)
    scene = SceneBuilder(SceneConfig(root_prim_path="/World/Station", ground_color=(.028, .034, .045)))
    for item, strength in (("Distant", 1150.), ("Dome", 170.)):
        stage.GetPrimAtPath("/World/Station/Lighting/"+item).GetAttribute("inputs:intensity").Set(strength)
    scene.add_ground_plane(size=38., center=(0., -2., -.85))
    bench = scene.add_cell_workbench("Weld", position=(.79, .65, -.85), size=(1.8, 1.8, .8),
                                     color=(.047, .063, .080))
    scene.add_pipe_base_plate("Weld", (-.79, -.65, .85))
    parts = sorted(initial["tubes"])
    tubes = [pipe_lift.build_experiment(stage, np.zeros(3), .25, with_cradle=False, block_path="/World/"+p)
             for p in parts]
    pipe_transfer.build_target(stage, bench, tubes[0])
    material = UsdShade.Material.Get(stage, "/World/TestMaterial")
    seat, _, _, show_a = inspection_transfer.build_carrier(stage, material)
    _, _, _, show_b = parallel_fleet.build_second(stage, material)
    multi_supply.build_infeed(stage, material, seat, tubes[:3], show_a)
    line_supply.mark_lane(stage, ref["route"]["waypoints_m"], "/World/OutboundLane", (.95, .59, .09))
    line_supply.mark_lane(stage, report["fleet"]["repair_waypoints_m"][1:4],
                          "/World/RepairLane", (.24, .55, .97))
    clamps = weld_clamps.build_clamps(stage, tool_change.TARGET, material)
    station = inspection_bench.build_inspection_bench(stage, ref["stage_origin_m"], material)
    base = np.asarray(station["base_m"])
    multi_motion.build_outputs(stage, material, base)
    mount2, _ = build_receiver(stage, identifier, default, setup, robot, initial["receiver_rad"], base)
    rack = tool_rack.build_rack(stage, tool_change.GRIPPER, tool_change.TORCH, mount["gripper_base_path"])

    def op_at(path):
        prim = stage.GetPrimAtPath(path)
        xf = UsdGeom.Xformable(prim)
        inv = np.linalg.inv(_usd_rigid_matrix(UsdGeom.XformCache(), prim.GetParent(), meters))
        xf.ClearXformOpOrder()
        op = xf.AddTransformOp(opSuffix="replay")
        def place(world):
            local = inv @ world
            local[:3, 3] /= meters
            op.Set(Gf.Matrix4d(*local.T.flatten().tolist()))
        return place

    def arm(m):
        model = UsdMountedArmModel(stage, m)
        cache = UsdGeom.XformCache()
        hand, root = [_usd_rigid_matrix(cache, stage.GetPrimAtPath(m[k]), meters)
                      for k in ("gripper_base_path", "gripper_root_path")]
        transform = np.asarray(m["desired_flange_to_base_matrix_m"]) @ np.linalg.inv(hand) @ root
        tools = op_at(m["gripper_root_path"])
        links = []
        for name in model.names:
            joint = UsdPhysics.RevoluteJoint.Get(stage, m["robot_path"]+"/joints/"+name)
            links.append(op_at(joint.GetBody1Rel().GetTargets()[0]))

        def draw(q, parked=False):
            pose = model.base_world
            for link, angle, (axis, a, b) in zip(links, q, model.joints):
                pose = pose @ a @ _rotation(axis, angle) @ b
                link(pose)
            flange = pose @ model.terminal_to_flange
            dock = tool_change.pose(tool_change.DOWN, tool_change.GRIPPER)
            tools((dock if parked else flange) @ transform)
            return flange
        return draw

    main, receiver = arm(mount), arm(mount2)
    torch = op_at(rack["torch_path"])
    tubes_at = {p: op_at("/World/"+p) for p in parts}
    final = {p["part_id"]: p["lead_s"] for p in report["comparison"]["dynamic"]["parts"]}
    releases = {p["part_id"]: p["first_service_s"] for p in report["comparison"]["dynamic"]["parts"]}
    # The projected output magazine indexes a finished part out of view
    # after the receiver retreats. Rework stays at the actual amber saddle.
    pads = []
    for p, axis in zip(clamps["body_paths"], clamps["inward_axes"]):
        attr = stage.GetPrimAtPath(p).GetAttribute("xformOp:translate")
        pads.append((attr, attr.Get(), Gf.Vec3d(*axis)*clamps["travel_m"]))
    arc = _Arc(stage, .032)
    beam = UsdGeom.Cube.Define(stage, "/World/ScanBeam")
    beam.CreateSizeAttr(1.)
    beam.CreateDisplayColorAttr([Gf.Vec3f(.02, 1., .45)])
    scan = beam.AddTranslateOp()
    beam.AddScaleOp().Set(Gf.Vec3f(.006, .13, .003))
    cam = UsdGeom.Camera.Define(stage, "/World/ScheduleCamera")
    cam.CreateFocalLengthAttr(26.)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
    look = cam.AddTransformOp()
    view = get_active_viewport()
    view.camera_path = cam.GetPath()
    view.resolution = (1280, 720)
    origin = np.array(ref["stage_origin_m"])
    steps = report["comparison"]["dynamic"]["steps"]
    indexed = [s for s in sequence if s["phase"] == "INDEX_BANK"]
    supplies = [s for s in sequence if s["group"] == "SUPPLY"]

    def frame(t):
        tick = min(round(t*120), steps)
        t = tick/120
        state = replay.state(t)
        w = state["weld"] or {}
        r = state["receiver"] or {}
        g, p = w.get("group"), w.get("phase")
        u = w.get("u", 0.)
        grip_off = (g == "COUPLE" and p in ("CLEAR_GRIPPER", "TO_TORCH", "DOCK_TORCH",
                                              "LOCK_TORCH", "LIFT_TORCH", "VERIFY_TORCH")
                    or g == "TRACE" or (g == "RETURN" and p not in ("EXTRACT", "RETURN_TO_PIPE")))
        on = (g == "TRACE" or p in ("LIFT_TORCH", "VERIFY_TORCH", "LEAVE_SEAM",
                                    "OVER_RACK", "ALIGN_TORCH", "PARK_TORCH"))
        flange = main(state["q"], grip_off)
        receiver(state["receiver_rad"])
        body = (flange @ tool_change.pose(tool_change.DOWN.T, np.zeros(3)) if on
                else tool_change.pose(np.eye(3), tool_change.TORCH))
        torch(body)
        tip = (body @ [0., 0., -.250, 1.])[:3]
        normal = (tip-tool_change.TARGET)*[1., 0., 1.]
        normal /= np.linalg.norm(normal)
        surface = tool_change.TARGET+.0525*normal
        arc.update(tip, surface, normal, tool_change.pose(np.eye(3), tool_change.TARGET), p == "WELD")
        scan.Set(Gf.Vec3d(*(np.array(station["seat_m"])+[.51*(r.get("u", 0.)-.5), 0., .054]
                            if r.get("group") == "VISION" else (0., 0., -3.))))
        closed = (u if p == "CLAMP_CLOSE" else 1.-u if p == "UNCLAMP" else
                  float(g in ("COUPLE", "TRACE", "RETURN")))
        for attr, start, offset in pads:
            attr.Set(start+closed*offset)
        for k, show in (("A", show_a), ("B", show_b)):
            x, y, yaw = state["carriers"][k]
            pose = _rotation("Z", yaw)
            pose[:3, 3] = x-origin[0], y-origin[1], seat[2]
            show(pose)
        now = next((s for s in supplies if s["begin"] <= tick < s["end"]), None)
        idx = next((s for s in indexed if s["begin"] <= tick < s["end"]), None)
        def frac(s):
            return (tick-s["begin"])/(s["end"]-s["begin"])
        if idx:
            forks = multi_supply.fork_centers(seat, 1, "INDEX_BANK", frac(idx))
        else:
            forks = multi_supply.fork_centers(seat, 0, now["phase"] if now else "SUPPLY_DOCK",
                                              frac(now) if now else 1.)
        multi_supply.show_infeed(stage, forks)
        for name, (x, y, z, yaw) in state["tubes"].items():
            pose = _rotation("Z", yaw)
            if t > final[name]+2 or (t < releases[name] and y > (-4.5 if idx else -3.8)):
                z = -3.
            pose[:3, 3] = x, y, z
            tubes_at[name](pose)
        # Cut between moving-carrier tracking, workbench and optical station.
        moving = next((s for s in sequence if s["begin"] <= tick < s["end"] and
                       s["phase"] in ("SUPPLY_TRANSPORT", "TRANSPORT", "BACK_LOADED")), None)
        if moving and moving["phase"] == "BACK_LOADED" and moving["end"]-tick <= 17*120:
            aim, offset = np.array([-2.17, -1.72, -.17]), [-3.62, -4.48, 5.33]
            topic = moving
        elif moving:
            x, y, _ = state["carriers"][moving["carrier"]]
            aim = np.array([x-origin[0], y-origin[1], -.16])
            offset = [1.76, -2.32, 1.46]
            topic = moving
        elif (now and now["phase"].startswith("INFEED_")) or idx:
            aim, offset = np.array([-10.55, -5., -.09]), [-3.2, -2., 1.7]
            topic = now or idx
        elif p == "WELD":
            aim, offset = np.array([.16, .65, .192]), [-.61, .83, .39]
            topic = w
        elif tick == steps or (r and (not w or r["group"] in ("VISION", "RELOAD", "SORT")
                       or (r["group"] == "DELIVER" and g not in ("LOAD", "DELIVER")))):
            aim, offset = base+[0., .13, .17], [-2.08, -1.42, 1.73]
            topic = r
        else:
            aim, offset = np.array([-.05, .36, .17]), [-2.07, 2.18, 1.76]
            topic = w
        look.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(aim+offset)), Gf.Vec3d(*aim),
                                         Gf.Vec3d(0, 0, 1)).GetInverse())
        return dict(t=t, focus=topic, weld=w, receiver=r, completed=sum(at <= t for at in final.values()))

    times = ([float(v) for v in args.times.split(",")] if args.times else
             np.linspace(0., steps/120, args.frames))
    if not len(times) or any(not 0 <= t <= steps/120 for t in times):
        raise ValueError("expected times within the production run")
    target = args.out
    target.mkdir(parents=True, exist_ok=False)
    frame(times[0])
    for _ in range(35):
        app.update()
    print("[REPLAY] stage ready", len(times))
    records = []
    for i, t in enumerate(times):
        records.append(frame(t))
        if not app.is_running():
            raise RuntimeError("viewer closed")
        # Flush USD edits before camera capture, including hard cuts.
        for _ in range(4):
            app.update()
        capture_viewport_to_file(view, str((target/"warmup.png").resolve()))
        app.update()
        frame(t)
        for _ in range(4):
            app.update()
        capture_viewport_to_file(view, str((target/f"{i:05d}.png").resolve()))
        app.update()
        if i % 50 == 0:
            print("[REPLAY]", i, float(t))
    for _ in range(90):
        if _finished_png(target/f"{len(times)-1:05d}.png"):
            break
        app.update()
    if not all(_finished_png(target/f"{i:05d}.png") for i in range(len(times))):
        raise RuntimeError("incomplete frame set")
    (target/"shots.json").write_text(json.dumps(records), encoding="utf-8")
    print("[REPLAY] complete", len(times))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frames", type=int, default=1320)
    p.add_argument("--times")
    args = p.parse_args()
    from isaacsim import SimulationApp
    options = ["--/app/useFabricSceneDelegate=false", "--/app/asyncRendering=false",
               "--/app/renderer/waitIdle=true", "--/app/asyncRenderingLowLatency=false"]
    if os.getenv("ISAAC_NUCLEUS_DIR"):
        options.append("--/persistent/isaac/asset_root/default="+os.environ["ISAAC_NUCLEUS_DIR"])
    app = SimulationApp({"headless": True, "extra_args": options, "anti_aliasing": 0,
                         "renderer": "PathTracing", "samples_per_pixel_per_frame": 1,
                         "max_bounces": 3, "denoiser": True, "disable_viewport_updates": False})
    code = 1
    try:
        render(app, args)
        code = 0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
