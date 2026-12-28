"""Read-only USD observations at the welding dock, before any logical relocation.

No distance or fixture comparison in this report authorizes robot motion.
"""
import math

from fdw_sim.visualization.navigation_geometry import local_point_to_world_meters, stage_meters_per_unit


def _finite(values):
    values = [float(v) for v in values]
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite USD measurement")
    return values


def _collision_enabled(prim):
    from pxr import UsdPhysics
    return bool(prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())


def _payload(prim, meters):
    from pxr import Gf, UsdGeom, UsdPhysics
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    # move_part updates the first translation. Only predict a destination when
    # that translation actually specifies the primitive center in its parent.
    if (xf.GetResetXformStack() or not ops or ops[0].GetOpType() != UsdGeom.XformOp.TypeTranslate
            or ops[0].IsInverseOp() or any(op.GetOpType() in (
                UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeTransform) for op in ops[1:])):
        raise ValueError("unsupported payload transform stack")
    rigid = UsdPhysics.RigidBodyAPI(prim)
    info = {
        "path": str(prim.GetPath()), "shape": str(prim.GetTypeName()),
        "collision_enabled": _collision_enabled(prim),
        "dynamic_rigid_body": bool(rigid and rigid.GetRigidBodyEnabledAttr().Get()
                                   and not rigid.GetKinematicEnabledAttr().Get()),
    }
    if prim.IsA(UsdGeom.Cylinder):
        cylinder = UsdGeom.Cylinder(prim)
        axis = str(cylinder.GetAxisAttr().Get())
        transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        axes = {name: transform.TransformDir(direction) * meters for name, direction in
                zip("XYZ", (Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis()))}
        height, radius = cylinder.GetHeightAttr().Get(), cylinder.GetRadiusAttr().Get()
        radial = [v for k, v in axes.items() if k != axis]
        length, *diameters = _finite([
            height * axes[axis].GetLength(), *(2 * radius * v.GetLength() for v in radial),
        ])
        if min(length, *diameters) <= 0:
            raise ValueError("invalid cylinder dimensions")
        # Exact vertical extent of the transformed cylinder, retaining its dock orientation.
        half_z, = _finite([abs(axes[axis][2]) * height / 2 + radius * math.hypot(*(v[2] for v in radial))])
        info.update(axis_local=axis, axis_world=_finite(axes[axis].GetNormalized()),
                    length_m=length, transverse_diameters_m=diameters,
                    half_height_world_m=half_z)
    elif prim.IsA(UsdGeom.Cube):
        frame = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        side = UsdGeom.Cube(prim).GetSizeAttr().Get() * meters
        half_z, = _finite([side * sum(abs(frame[i][2]) for i in range(3)) / 2])
        if half_z <= 0:
            raise ValueError("invalid cube dimensions")
        info["half_height_world_m"] = half_z
    else:
        raise ValueError("center measurement requires a workshop cylinder or cube")
    return info


def _buffer_top(support, meters, target):
    """Top of the horizontal marker box under the requested center in world metres."""
    from pxr import Gf, UsdGeom
    from fdw_sim.visualization.navigation_geometry import world_meters_to_local_point
    if not support or not support.IsA(UsdGeom.Cube):
        raise ValueError("missing input buffer box")
    frame = UsdGeom.XformCache().GetLocalToWorldTransform(support)
    half = UsdGeom.Cube(support).GetSizeAttr().Get() / 2
    local = world_meters_to_local_point(support.GetStage(), support.GetPath(), target)
    if (half <= 0 or max(map(abs, local[:2])) > half or frame[2][2] <= 0
            or any(abs(frame[i][2]) > 1e-8 or abs(frame[2][i]) > 1e-8 for i in (0, 1))):
        raise ValueError("destination center not above horizontal input buffer")
    return frame.Transform(Gf.Vec3d(0, 0, half))[2] * meters


def _measure_weld_jig(scene, cell, jig, meters, target):
    """Check the composed visual seat and its four V faces, without inferring contact."""
    from pxr import UsdGeom
    from fdw_sim.visualization.pipe_fixture import JIG_WORLD_M, PIPE_RADIUS_M
    stage = scene._stage
    root = jig["root_path"]
    if root != cell + "/WeldJig" or stage.GetPrimAtPath(cell + "/InputBuffer") or jig["physical"]:
        raise ValueError("expected an isolated visual weld jig at the input")
    seat = local_point_to_world_meters(stage, root, (0., 0., 0.))
    axes = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    directions = [tuple(v - origin for v, origin in zip(
        local_point_to_world_meters(stage, root, axis), seat)) for axis in axes]
    error = math.dist(target, seat)
    if (error > 1e-6 or math.dist(seat, JIG_WORLD_M) > 1e-6 or
            any(math.dist(a, b) > 1e-6 for a, b in zip(axes, directions))):
        raise ValueError("weld jig seat or orientation differs from placement target")
    footprint = scene._get_origin_centered_footprint(root)
    if footprint is None or math.dist(footprint, jig["base_size_m"][:2]) > 1e-6:
        raise ValueError("unexpected weld jig footprint")
    bench = stage.GetPrimAtPath(cell + "/Workbench")
    top = _buffer_top(bench, meters, seat)
    for dx in (-footprint[0]/2, footprint[0]/2):
        for dy in (-footprint[1]/2, footprint[1]/2):
            _buffer_top(bench, meters, (seat[0]+dx, seat[1]+dy, seat[2]))
    base = stage.GetPrimAtPath(root + "/Base")
    if (abs(top + jig["height_m"] - seat[2]) > 1e-6 or
            abs(_buffer_top(base, meters, seat) - top - jig["base_size_m"][2]) > 1e-6):
        raise ValueError("weld jig base is not seated on the workbench")
    # On each 45-degree rail, the top face centre is the nominal tangent point.
    tangent = PIPE_RADIUS_M / math.sqrt(2)
    for path, (sign, y) in zip(jig["support_paths"],
            [(sign, y) for y in jig["saddle_offsets_y_m"] for sign in (-1, 1)], strict=True):
        rail = stage.GetPrimAtPath(path)
        if not rail or not rail.IsA(UsdGeom.Cube) or _collision_enabled(rail):
            raise ValueError("expected four visual weld jig rails")
        face = local_point_to_world_meters(stage, path, (0., 0., UsdGeom.Cube(rail).GetSizeAttr().Get()/2))
        expected = (seat[0] + sign*tangent, seat[1] + y, seat[2] - tangent)
        if math.dist(face, expected) > 1e-6:
            raise ValueError("weld jig rail differs from nominal pipe seat")
    return dict(jig, seat_world_m=seat, seat_error_m=error, axis_world=directions[1],
                footprint_m=footprint, bench_top_m=top)


def _fanuc_screen(stage, arm_path, meters, center):
    """Triangle inequality for J1 to flange; only excludes, never proves reach.

    Each adjacent pair of joint origins is expressed in the same rigid link's
    frame, so their distance does not depend on the instantaneous joint angles.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    from fdw_sim.visualization.robot_model_export import _usd_rigid_matrix

    root = stage.GetPrimAtPath(arm_path)
    if not root:
        raise ValueError("missing robot USD")
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    joints = sorted((p for p in prims if p.IsA(UsdPhysics.RevoluteJoint)), key=lambda p: p.GetName())
    if [p.GetName() for p in joints] != [f"J{i}" for i in range(1, 7)]:
        raise ValueError("expected a unique FANUC J1-J6 chain")
    cache = UsdGeom.XformCache()

    def body(path):
        prim = stage.GetPrimAtPath(path)
        if not prim or not path.HasPrefix(root.GetPath()) or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError("missing or external FANUC rigid body")
        return _usd_rigid_matrix(cache, prim, meters)

    visited = set()
    previous = None
    segments = []
    for p in joints:
        joint = UsdPhysics.RevoluteJoint(p)
        parents = joint.GetBody0Rel().GetTargets()
        children = joint.GetBody1Rel().GetTargets()
        if (not joint.GetJointEnabledAttr().Get() or len(parents) != 1 or len(children) != 1
                or (previous is not None and parents[0] != previous) or parents[0] in visited):
            raise ValueError("invalid FANUC joint chain")
        visited.add(parents[0])
        frame = body(parents[0])
        origin = _finite(v * meters for v in joint.GetLocalPos0Attr().Get())
        if previous is None:
            base_matrix = frame.tolist()
            base = frame[:3, 3].tolist()
            pivot = _finite(frame[:3, :3] @ origin + frame[:3, 3])
        else:
            segments.append(math.dist(last_origin, origin))
        previous = children[0]
        last_origin = _finite(v * meters for v in joint.GetLocalPos1Attr().Get())

    terminal = body(previous)
    flanges = [p for p in prims if p.GetName() == "flange"]
    if (previous in visited or len(flanges) != 1 or flanges[0].GetParent().GetPath() != previous
            or not flanges[0].IsA(UsdGeom.Xformable) or flanges[0].HasAPI(UsdPhysics.RigidBodyAPI)
            or UsdGeom.Xformable(flanges[0]).GetResetXformStack()):
        raise ValueError("expected a fixed flange on J6")
    flange = _usd_rigid_matrix(cache, flanges[0], meters)
    offset = terminal[:3, :3].T @ (flange[:3, 3] - terminal[:3, 3])
    segments.append(math.dist(last_origin, offset))
    radius, distance = _finite((sum(segments), math.dist(pivot, center)))
    return base, {
        "assumption": "fixed arm base; TCP at payload center; no IK or collision validation",
        "base_world_matrix_m": base_matrix, "pivot_world_m": pivot,
        "flange_radius_upper_bound_m": radius,
        "payload_center_distance_m": distance,
        "minimum_extra_reach_from_flange_m": max(0., distance - radius),
    }


def measure_handoff_geometry(scene, cell_id, part_id, destination_local, robot_name, *, weld_jig=None):
    """Observe the displayed part and actual parent frame used by SceneBuilder.move_part."""
    report = {
        "status": "UNAVAILABLE", "physical_handoff_verified": False,
        "payload_center_world_m": None, "destination_world_m": None,
        "arm_base_world_m": None, "reach_screen": None,
        "horizontal_distance_m": None, "vertical_delta_m": None,
        "blockers": ["no_validated_workshop_grasp_adapter"], "errors": [],
        "fixture_reference": {"shape": "Cube", "mass_kg": .05,
                              "horizontal_range_m": [.10, .15], "same_height_yaw_arc": True},
    }
    blockers = report["blockers"]
    try:
        stage = getattr(scene, "_stage", None)
        if stage is None:
            raise ValueError("workshop USD stage unavailable")
        from pxr import UsdGeom
        if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
            raise ValueError("expected Z-up workshop")
        meters = stage_meters_per_unit(stage)
        path = scene.get_part_path(part_id)
        prim = stage.GetPrimAtPath(path) if path else None
        if not prim or not prim.IsLoaded() or not prim.IsActive():
            raise ValueError("missing payload geometry")
        payload = _payload(prim, meters)
        center = local_point_to_world_meters(stage, path, (0, 0, 0))
        target = local_point_to_world_meters(stage, prim.GetParent().GetPath(), destination_local)
        horizontal, vertical = _finite((math.dist(center[:2], target[:2]), target[2] - center[2]))
        report.update(status="PARTIAL", payload=payload, payload_center_world_m=list(center),
                      destination_world_m=list(target), horizontal_distance_m=horizontal,
                      vertical_delta_m=vertical)
        if not payload["dynamic_rigid_body"]:
            blockers.append("payload_not_dynamic")
        if not payload["collision_enabled"]:
            blockers.append("payload_collision_unavailable")
        if payload["shape"] != "Cube":
            blockers.append("different_from_test_block_shape")
        low, high = report["fixture_reference"]["horizontal_range_m"]
        if not low <= horizontal <= high:
            blockers.append("outside_fixture_horizontal_range")
        if abs(vertical) > .001:
            blockers.append("outside_fixture_same_height_transfer")
        cell = scene.get_cell_path(cell_id)
        if not cell:
            raise ValueError("missing welding cell")
        support = stage.GetPrimAtPath(f"{cell}/InputBuffer")
        report["input_buffer_collision_enabled"] = bool(support and _collision_enabled(support))
        if not report["input_buffer_collision_enabled"]:
            blockers.append("input_buffer_collision_unavailable")
        if weld_jig is not None:
            try:
                measured = _measure_weld_jig(scene, cell, weld_jig, meters, target)
                report["weld_jig"] = measured
                # Keep the original input datum for offline jaw-offset screening.
                # This is the pipe bottom at its nominal seat, not a horizontal face.
                top = measured["seat_world_m"][2] - measured["pipe_radius_m"]
                report["destination_vertical_gap_to_buffer_m"] = target[2] - payload["half_height_world_m"] - top
            except Exception as exc:
                report["errors"].append(f"weld jig: {exc}")
                blockers.append("weld_jig_geometry_unavailable")
        elif "half_height_world_m" in payload:
            try:
                top = _buffer_top(support, meters, target)
                gap, = _finite([target[2] - payload["half_height_world_m"] - top])
                report["destination_vertical_gap_to_buffer_m"] = gap
                if gap < -1e-6:
                    blockers.append("nominal_payload_below_buffer_top")
            except Exception as exc:
                report["errors"].append(f"input buffer: {exc}")
                blockers.append("buffer_height_unknown")
        if robot_name != "fanuc_crx10ia":
            raise ValueError("reach screen is specific to FANUC CRX-10iA")
        base, screen = _fanuc_screen(stage, f"{cell}/RobotArm", meters, center)
        report.update(arm_base_world_m=base, reach_screen=screen)
        if not report["errors"]:
            report["status"] = "MEASURED"
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        blockers.append("incomplete_geometry_measurements")
    return report
