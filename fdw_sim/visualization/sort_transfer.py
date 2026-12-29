"""Single-robot sorting of three inspected pipes into independent output racks."""
import math

import numpy as np

from .handoff_reach import _ik
from .inspection_bench import BASE_WORLD_M, SEAT_WORLD_M, build_inspection_bench
from .pipe_fixture import build_weld_jig
from .pipe_lift import APPROACH, TCP_Z_M, build_experiment
from .pipe_transfer import smooth
from .pipe_transfer_evidence import PHASES
from .sort_racks import RACKS, PAINT, build_sort_racks

TURN = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
SEAT = TURN.T @ np.subtract(SEAT_WORLD_M, BASE_WORLD_M)
# Side buffers hold the other two inspected samples. All three are present
# before the first physics step and remain dynamic until the run ends.
SOURCES = np.array([SEAT, SEAT+[.252, -.240, 0], SEAT+[-.275, 0., 0.]])
TRAVEL_Z = SEAT[2]+.153
DURATIONS = dict(zip(PHASES, (2.5, .75, 3., 2.5, 1.5, 7., .75, 3., 3., 1., 2.5)))
RETURN_SEC = 5.


def plan(model, orders):
    """Continuous fixed-wrist IK, including open-jaw returns above parked pipes."""
    tool = model.terminal_to_flange @ model.flange_to_tcp
    goal = np.eye(4)
    goal[:3, :3] = APPROACH
    # Choose the equivalent wrist turn below zero at initialization. The
    # previous +221 degree branch reaches its stop on the first carry.
    q = np.deg2rad([48.84, 37.81, 27.09, 0., -79.28, -138.84])

    def solve(points):
        nonlocal q
        path = []
        for pos in points:
            goal[:3, 3] = pos+[0, 0, TCP_Z_M]
            try:
                new, dist, angle = _ik(model.joints, model.base_world, tool, model.limits, goal, q)
            except ValueError as exc:
                raise ValueError(f"IK failed at {pos} after {np.rad2deg(q)}") from exc
            if (not 0 <= dist <= 1.e-6 or not 0 <= angle <= 1.e-6
                    or not np.max(np.abs(q-new)) < math.radians(1)
                    or np.any(new < model.limits[:, 0]) or np.any(new > model.limits[:, 1])):
                raise ValueError(f"invalid path at {pos}: {np.rad2deg(new)} vs {np.rad2deg(q)}")
            q = new
            path.append(q)
        return np.array(path)

    def across(a, b):
        t = np.linspace(0., 1., 651)[:, None]
        return solve((1-t)*a+t*b+(4*t*(1-t))*[.065, 0., 0.])

    batches = []
    for i, order in enumerate(orders):
        pick = SOURCES[i]
        target = np.array(RACKS[order["rack"]])
        approach = pick+[0, 0, .12]
        lift = pick+[0, 0, .10]
        start = np.array([*pick[:2], TRAVEL_Z])
        end = np.array([*target[:2], TRAVEL_Z])
        paths = {}
        if i:
            paths["RETURN_OPEN"] = across(prev, approach)
        paths["APPROACH_OPEN"] = solve(np.linspace(approach, pick, 101))
        paths["LIFT"] = solve(np.linspace(pick, lift, 101))
        paths["CLEAR_BENCH"] = solve(np.linspace(lift, start, 61))
        paths["CARRY"] = across(start, end)
        # Compensate for the measured pad travel at roll-out.
        paths["LOWER"] = solve(np.linspace(end, target-[0, 0, .001], 161))
        paths["RETRACT_OPEN"] = paths["LOWER"][::-1]
        q = paths["RETRACT_OPEN"][-1]
        prev = end
        batches.append(paths)
    return batches


def build_cell(stage, orders):
    from pxr import Gf, UsdGeom, UsdShade
    from .bead_specimen import _mesh
    from .scene_builder import SceneBuilder, SceneConfig
    scene = SceneBuilder(SceneConfig(root_prim_path="/World/Station"))
    scene.add_ground_plane(size=18., center=(0., 0., -.85))
    fixtures = []
    for i, order in enumerate(orders):
        pos = SOURCES[i] + TURN.T @ np.array(order["measured_offset_m"])
        f = build_experiment(stage, pos, .25, with_cradle=False, block_path=f"/World/SortedPipe{i+1}")
        fixtures.append(f)
        path, meters = f["block_path"], f["meters_per_unit"]
        UsdGeom.Mesh.Get(stage, path).CreateDisplayColorAttr().Set([Gf.Vec3f(.019, .24, .33)])
        # Noncolliding crown with the original angular cutout. These are
        # children of a single dynamic pipe, never driven from the wrist.
        theta = np.arange(720)*math.pi/360
        gap = order["synthetic_gap_center_deg"] or 0.
        for name, y, width, radius, color in (
                ("Bead", 0., .0036, .0542, (.94, .41, .052)),
                ("Tag", -.218, .013, .0529, PAINT[order["rack"]])):
            points, faces = [], []
            for k, a in enumerate(theta):
                for side in (-1, 1):
                    points.append([radius*math.sin(a), y+side*width, radius*math.cos(a)])
                if name == "Bead" and abs(math.remainder(math.degrees(a)+.25-gap, 360)) < order["synthetic_gap_deg"]/2:
                    continue
                j = 2*((k+1) % len(theta))
                faces.extend([2*k, j, j+1, 2*k+1])
            _mesh(stage, path+"/"+name, meters, points, faces, color, (0., 0., 0.), .25, .44)

    material = UsdShade.Material.Get(stage, "/World/TestMaterial")
    station = build_inspection_bench(stage, np.asarray(BASE_WORLD_M), material)
    # The right buffer replaces the painted bench scale at this location.
    for child in list(stage.GetPrimAtPath(station["bench_path"]).GetChildren()):
        if child.GetName() == "Scale" or child.GetName().startswith("Mark"):
            stage.RemovePrim(child.GetPath())
    # Express the entire bench and camera in the receiver arm base frame.
    root = UsdGeom.Xformable(stage.GetPrimAtPath(station["bench_path"]))
    translate, rotation = root.GetOrderedXformOps()
    translate.Set(Gf.Vec3d(*(TURN.T @ np.asarray(translate.Get()))))
    rotation.Set(0.)
    station_center = UsdGeom.XformCache().GetLocalToWorldTransform(
        stage.GetPrimAtPath(station["root_path"])).ExtractTranslation()
    if not np.allclose(np.array(station_center)*meters, SEAT, atol=1.e-6):
        raise ValueError("inspection frame mismatch")
    racks = build_sort_racks(stage, material)
    for i, (fixture, order) in enumerate(zip(fixtures, orders)):
        source = (build_weld_jig(stage, f"/World/InputBuffer{i}", SOURCES[i],
                                 physical=True, material=material) if i else station)
        target = racks[order["rack"]]
        fixture.update(support_path=source["root_path"], support_paths=source["support_paths"],
                       target_support_path=target["root_path"], target_support_paths=target["support_paths"])
    return fixtures, racks


def camera(phase, u, center):
    """Keep the near ends of all three colour-coded racks in shot on release."""
    wide = np.array([.61, -.065, .218])
    wide_eye = np.array([1.52, -2.56, 2.04])
    close = np.asarray(center)+[0., 0., .058]
    close_eye = close+[.62, -.94, .56]
    if phase in ("CLOSE_CONTACT", "SETTLE_ON_SUPPORT", "LIFT", "APPROACH_OPEN"):
        w = smooth(u/.84) if phase == "APPROACH_OPEN" else 1.
    elif phase == "CLEAR_BENCH":
        w = 1.-smooth(u)
    else:
        w = 0.
    if phase in ("LOWER", "OPEN_RELEASE", "REST_ON_JIG", "RETRACT_OPEN"):
        close = np.array([.685, -.491, .116])
        close_eye = close+[.157, -1.33, 1.042]
        w = smooth(u/.8) if phase == "LOWER" else (1.-smooth((u-.35)/.65) if phase == "RETRACT_OPEN" else 1.)
    return wide_eye*(1-w)+close_eye*w, wide*(1-w)+close*w
