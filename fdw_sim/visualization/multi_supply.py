"""Three free pipes on an indexing bank feeding the same MiR100 dock.

Index numbers start at zero.  INDEX_BANK uses the *next* pipe's index.
All coordinates in this module are metres relative to the welding robot,
except for the route waypoints, which retain line_supply's workshop frame.
"""
import math

import numpy as np

from . import line_supply as single
from .line_supply import SOURCE_XY, SupplyRoute, mark_lane
from .pipe_fixture import PIPE_BASE_XYZ_M


COUNT = 3
PITCH_M = .640
INDEX_SEC = 5.
_LIFT = "/World/Feeder/Lift"


def fork_centers(mobile_seat, index, phase, u):
    """Retain spent forks at their low, retracted pose throughout the run."""
    if (not isinstance(index, (int, np.integer)) or not 0 <= index < COUNT
            or not 0. <= u <= 1. or not np.isfinite(mobile_seat).all()):
        raise ValueError("invalid fork bank request")
    high = single.fork_center(mobile_seat, "INFEED_SETTLE", 0.)
    low = single.fork_center(mobile_seat, "SUPPLY_DOCK", 1.)
    targets = np.tile(high, (COUNT, 1))
    targets[:index] = low
    slot = index
    if phase == "INDEX_BANK":
        if index == 0:
            raise ValueError("the first pipe already faces the dock")
        slot = index-1 + single._ease(u/.94)
    else:
        targets[index] = single.fork_center(mobile_seat, phase, u)
    targets[:, 1] += (np.arange(COUNT)-slot)*PITCH_M
    return targets


def command_infeed(forks, mobile_seat, index, phase, u, meters):
    if len(forks) != COUNT or not 0. < meters < math.inf:
        raise ValueError("invalid fork views or scale")
    targets = fork_centers(mobile_seat, index, phase, u)
    for view, target in zip(forks, targets):
        view.set_kinematic_targets(np.array([[*(target/meters), 0., 0., 0., 1.]], np.float32),
                                   np.array([0], np.int32))


def check_forks(measured_forks, mobile_seat, index, phase, u):
    expected = fork_centers(mobile_seat, index, phase, u)
    actual = np.asarray(measured_forks)
    if (actual.shape != expected.shape or not np.isfinite(actual).all()
            or np.linalg.norm(actual-expected, axis=1).max() > .001):
        raise ValueError("fork bank deviated from commanded pose")


def check_waiting(center_m, axis, infeed_n, measured_fork_m, step):
    """Require both saddles to support each standby pipe, including indexing."""
    center, axis, loads, fork = map(np.asarray, (center_m, axis, infeed_n, measured_fork_m))
    if (center.shape != (3,) or axis.shape != (3,) or fork.shape != (3,)
            or loads.shape != (4,) or not np.isfinite([center, axis, fork]).all()
            or not np.isfinite(loads).all() or (loads < 0.).any() or not step >= 1):
        raise ValueError("invalid waiting pipe feedback")
    if (np.linalg.norm(center-fork) > .003 or abs(np.linalg.norm(axis)-1.) > .001
            or np.linalg.norm(axis-[0., 1., 0.]) > math.radians(2.)):
        raise ValueError("waiting pipe slipped out of its fork")
    # Initial clearance is 0.5 mm. Allow 0.1 s at 120 Hz once at startup.
    if step > 12 and loads.reshape(2, 2).sum(axis=1).min() < .01:
        raise ValueError("waiting pipe lost front/rear support")


def build_infeed(stage, material, mobile_seat, fixtures, show_carrier):
    """Author all three saddles and initial pipe positions before physics reset."""
    from pxr import Gf, Sdf, UsdGeom
    if len(fixtures) != COUNT or len({f["block_path"] for f in fixtures}) != COUNT:
        raise ValueError("expected three distinct pipe fixtures")
    roots = (single._BODY, single._DISPLAY, _LIFT)
    if any(stage.GetPrimAtPath(root+str(i)) for root in roots for i in range(1, COUNT)):
        raise ValueError("fork bank already present")
    base = single.build_infeed(stage, material, mobile_seat, fixtures[0], show_carrier)
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    layer = stage.GetEditTarget().GetLayer()
    starts = fork_centers(mobile_seat, 0, "INFEED_SETTLE", 0.)
    bank = []
    for i, (fixture, start) in enumerate(zip(fixtures, starts)):
        suffix = str(i) if i else ""
        body = single._BODY+suffix
        if i:
            for root in roots:
                if not Sdf.CopySpec(layer, Sdf.Path(root), layer, Sdf.Path(root+suffix)):
                    raise RuntimeError("failed to author additional supply fork")
            stage.GetPrimAtPath(body).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*start)/scale)
            pipe = stage.GetPrimAtPath(fixture["block_path"])
            center = start+[0., 0., fixture["initial_clearance_m"]]
            pipe.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*center)/scale)
        paths = [p.replace(single._BODY, body, 1) for p in base["support_paths"]]
        bank.append(dict(base, body_path=body, support_paths=paths, initial_fork_m=start.tolist(),
                         block_path=fixture["block_path"], index=i, pitch_m=PITCH_M))

    # Fixed bed spans both end positions. Only the three cross slides translate
    # laterally; the lifts can extend independently along each slide.
    for name in ("Foot", "Top", "Bumper"):
        size = stage.GetPrimAtPath("/World/Feeder/"+name).GetAttribute("xformOp:scale")
        size.Set(size.Get()+Gf.Vec3f(0., 2*(COUNT-1)*PITCH_M/scale, 0.))
    origin = np.array([*SOURCE_XY, 0.])-PIPE_BASE_XYZ_M
    for name, x in (("GuideA", 1.49), ("GuideB", 2.69)):
        guide = stage.GetPrimAtPath("/World/Feeder/"+name)
        guide.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*(origin+[x, 0., .304]))/scale)
        guide.GetAttribute("xformOp:scale").Set(Gf.Vec3f(.065, 2*(COUNT-1)*PITCH_M+.58, .036)/scale)
    for i, start in enumerate(starts):
        single._box(stage, f"/World/Feeder/Slide{i}", (origin[0]+2.10, start[1], origin[2]+.34),
                    (1.72, .265, .036), (.032, .22, .34), scale)
    show_infeed(stage, starts)
    return bank


def show_infeed(stage, measured_forks):
    """Update only render geometry from measured physics poses."""
    from pxr import Gf, UsdGeom
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    z = .358-PIPE_BASE_XYZ_M[2]
    for i, p in enumerate(np.asarray(measured_forks, dtype=float)):
        suffix = str(i) if i else ""
        display = stage.GetPrimAtPath(single._DISPLAY+suffix)
        display.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*p)/scale)
        lift = stage.GetPrimAtPath(_LIFT+suffix)
        lift.GetAttribute("xformOp:translate").Set(Gf.Vec3d(p[0]+1.51, p[1], z)/scale)
        lift.GetAttribute("xformOp:scale").Set(Gf.Vec3f(1., 1., p[2]-.16-z))
        slide = stage.GetPrimAtPath(f"/World/Feeder/Slide{i}")
        slide.GetAttribute("xformOp:translate").Set(
            Gf.Vec3d(SOURCE_XY[0]+2.10-PIPE_BASE_XYZ_M[0], p[1], z-.018)/scale)


def camera(phase, u, center, vehicle):
    if phase in ("INDEX_BANK", "INFEED_SETTLE"):
        aim = np.asarray(vehicle)+[1.25, 0., -.10]
        return aim+[-3.35, -2.10, 2.05], aim
    return single.camera(phase, u, center, vehicle)
