"""One free tube transferred by a powered V fork to the line's MiR100.

All positions except SupplyRoute.sample() and waypoints are relative to the
welding FANUC. Only the fork and carrier receive kinematic motion commands.
"""
import math
from itertools import pairwise

import numpy as np

from .inspection_route import InspectionRoute, _Leg, _verify_survey
from .pipe_fixture import PIPE_BASE_XYZ_M, PIPE_DOCK_XY_M, PIPE_RADIUS_M


SOURCE_XY = (13.05, 4.90)
_REACH = 1.18
_RISE = .17
_CLEAR = .115
_BODY = "/World/Infeed"
_DISPLAY = "/World/InfeedDisplay"


def _ease(t):
    x = max(0., min(1., t))
    return x**3*(10.-15.*x+6.*x*x)


def _dock(mobile_seat):
    return np.array([*np.subtract(SOURCE_XY, PIPE_BASE_XYZ_M[:2]), mobile_seat[2]])


def fork_center(mobile_seat, phase, u):
    """V contact centre. Decelerate to rest before passing the load to the AMR."""
    if not 0. <= u <= 1.:
        raise ValueError("invalid fork travel fraction")
    x, z = _REACH, _RISE
    if phase == "INFEED_EXTEND":
        x *= 1.-_ease(u/.94)
    elif phase == "INFEED_LOWER":
        x, z = 0., _RISE*(1.-_ease(u/.55)) - _CLEAR*_ease((u-.61)/.33)
    elif phase == "INFEED_RETRACT":
        x, z = _REACH*_ease(u/.94), -_CLEAR
    elif phase in ("SUPPLY_TRANSPORT", "SUPPLY_DOCK"):
        z = -_CLEAR
    elif phase != "INFEED_SETTLE":
        raise ValueError("unknown supply phase")
    return _dock(mobile_seat)+[x, 0., z]


class SupplyRoute:
    waypoints = (SOURCE_XY, (SOURCE_XY[0], PIPE_DOCK_XY_M[1]), PIPE_DOCK_XY_M)

    def __init__(self):
        a, b, c = self.waypoints
        poses = [(*a, 0.), (*a, math.pi/2), (*b, math.pi/2), (*b, 0.), (*c, 0.)]
        self.legs = [_Leg.build(p, q) for p, q in pairwise(poses)]
        self.duration = round(sum(leg.duration for leg in self.legs), 1)
        self.durations = dict(INFEED_SETTLE=1., INFEED_EXTEND=5., INFEED_LOWER=5.,
                              INFEED_RETRACT=3., SUPPLY_TRANSPORT=self.duration, SUPPLY_DOCK=1.)

    def sample(self, phase, u):
        if phase not in self.durations or not 0. <= u <= 1.:
            raise ValueError("invalid supply segment or fraction")
        if phase == "SUPPLY_DOCK":
            return self.legs[-1].end
        if phase != "SUPPLY_TRANSPORT":
            return self.legs[0].start
        t = u*self.duration
        for leg in self.legs:
            if t < leg.duration:
                return leg.sample(t)
            t -= leg.duration
        return self.legs[-1].end

    def audit(self, survey):
        if tuple(survey["docks"]["MATERIAL_CELL_01"]) != SOURCE_XY:
            raise ValueError("material dock mismatch")
        # The common survey validator requires a weld-to-inspection walk.
        # Include the inbound aisle in both directions to retain its dock checks.
        points = (*reversed(self.waypoints), *self.waypoints[1:], *InspectionRoute.waypoints[1:])
        result = _verify_survey(survey, points)
        # The retracted fork toe is the nearest part of the added feeder.
        if result["obstacle_inflation_m"] >= _REACH-.10:
            raise ValueError("insufficient clearance to retracted feeder")
        return dict(result, status="PASSED", static_route_verified=True,
                    waypoints_m=self.waypoints, distance_m=sum(math.dist(a, b)
                    for a, b in pairwise(self.waypoints)), duration_s=self.duration,
                    wheel_physics_verified=False)

    def check(self, rows, mobile_seat, dt):
        """Gate each phase boundary using the complete prefix of measured ticks."""
        if not rows or not 0 < dt <= .02 or not np.isfinite(mobile_seat).all():
            raise ValueError("empty or invalid supply feedback")
        phases = list(self.durations)
        n = phases.index(rows[-1]["phase"])+1
        plan = [(p, round(self.durations[p]/dt)) for p in phases[:n]]
        if len(rows) != sum(count for _, count in plan):
            raise ValueError("incomplete supply trace")
        expected = [(p, (i+1)/count) for p, count in plan for i in range(count)]
        if any(r["phase"] != p for r, (p, u) in zip(rows, expected)):
            raise ValueError("out-of-order supply phases")

        def field(key, *shape):
            data = np.array([row[key] for row in rows])
            if (data.shape != (len(rows), *shape) or data.dtype.kind not in "fiu"
                    or not np.isfinite(data).all() or key.endswith("_n") and (data < 0.).any()):
                raise ValueError(f"invalid {key}")
            return data

        if not np.allclose(np.diff(field("time_s")), dt, atol=1e-6, rtol=0.):
            raise ValueError("missing supply tick")
        pipe, mobile, fork = field("center_m", 3), field("cradle_m", 3), field("infeed_m", 3)
        yaw, axis = field("yaw_rad"), field("axis", 3)
        plan_fork = np.array([fork_center(mobile_seat, p, u) for p, u in expected])
        drive = np.array([self.sample(p, u) for p, u in expected])
        drive[:, :2] -= PIPE_BASE_XYZ_M[:2]
        seat = np.column_stack((drive[:, :2], np.full(len(rows), mobile_seat[2])))
        if (np.linalg.norm(fork-plan_fork, axis=1).max() > .001
                or np.linalg.norm(mobile-seat, axis=1).max() > .001
                or abs(yaw-drive[:, 2]).max() > .001):
            raise ValueError("fork or MiR100 deviated from commanded route")
        on_fork = plan_fork[:, 2] > seat[:, 2]
        offset = pipe - np.where(on_fork[:, None], fork, mobile)
        error = np.linalg.norm(offset, axis=1)
        direction = np.column_stack((-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)))
        if (error.max() > .005 or error[-1] > .003
                or abs(np.linalg.norm(axis, axis=1)-1.).max() > .001
                or np.linalg.norm(axis-direction, axis=1).max() > math.radians(2.)
                or np.linalg.norm(np.diff(pipe, axis=0), axis=1).max()/dt > 1.55):
            raise ValueError("unseated pipe or discontinuous supply motion")
        a, b = field("infeed_n", 4), field("cradle_n", 4)
        if (field("pads_n", 2).max() > .01 or field("other_n").max() > .01
                or np.any(a[plan_fork[:, 2] < seat[:, 2]-.005] > .01)
                or np.any(b[plan_fork[:, 2] > seat[:, 2]+.005] > .01)):
            raise ValueError("unexpected support during supply")
        for row in rows:
            other = [row.get(k, ()) for k in ("source_n", "target_n", "clamp_n")]
            if any(not 0. <= value <= .01 for forces in (*other, *row.get("rack_n", {}).values())
                   for value in forces):
                raise ValueError("unexpected station contact during supply")
        # Allow initial settling of the 0.5 mm starting clearance. The rest
        # includes handover and all turns, without resets at phase boundaries.
        window = math.ceil(.1/dt)
        loads = (a+b).reshape(-1, 2, 2).sum(axis=2)
        sums = np.cumsum(np.vstack(([0., 0.], loads[window:])), axis=0)
        means = (sums[window:]-sums[:-window])/window
        if (means.min() < .01 or means.sum(axis=1).min() < .8*.25*9.81
                or (a if n < 3 else b)[-window:].reshape(-1, 2, 2).sum(axis=2).min() < .01):
            raise ValueError("missing front/rear supply support")
        return dict(status="PASSED_SIMULATED_SUPPLY" if n == len(phases) else "IN_PROGRESS", errors=[],
                    steps=len(rows), last_phase=phases[n-1], peak_position_error_m=float(error.max()),
                    final_position_error_m=float(error[-1]), minimum_saddle_mean_n=float(means.min()),
                    min_combined_mean_n=float(means.sum(axis=1).min()))


def command_infeed(view, mobile_seat, phase, u, meters):
    target = fork_center(mobile_seat, phase, u)
    view.set_kinematic_targets(np.array([[*(target/meters), 0., 0., 0., 1.]], np.float32),
                               np.array([0], np.int32))


def _box(stage, path, position, size, color, scale, yaw=0., tilt=0.):
    from pxr import Gf, UsdGeom
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.)
    shape.AddTranslateOp().Set(Gf.Vec3d(*position)/scale)
    if yaw:
        shape.AddRotateZOp().Set(yaw)
    if tilt:
        shape.AddRotateYOp().Set(tilt)
    shape.AddScaleOp().Set(Gf.Vec3f(*size)/scale)
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return shape.GetPrim()


def mark_lane(stage, waypoints, root="/World/InboundLane", color=(.07, .70, .65)):
    from pxr import UsdGeom
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    for index, (a, b) in enumerate(pairwise(waypoints)):
        start = np.array([*a, .001])-PIPE_BASE_XYZ_M
        angle = math.atan2(b[1]-a[1], b[0]-a[0])
        d = np.array([math.cos(angle), math.sin(angle), 0.])
        for i, along in enumerate(np.arange(.14, math.dist(a, b), .56)):
            for side, across in enumerate((-.70, .70)):
                p = start + along*d + across*np.cross(d, [0., 0., 1.])
                _box(stage, f"{root}/Dash{index}_{i}_{side}", p, (.32, .042, .001),
                     color, scale, yaw=math.degrees(angle))


def build_infeed(stage, material, mobile_seat, fixture, show_carrier):
    """Initial authoring only. Subsequent transfer uses two physical V contacts per end."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    dock = _dock(mobile_seat)
    start = fork_center(mobile_seat, "INFEED_SETTLE", 0.)
    if not stage.GetRootLayer().anonymous or stage.GetPrimAtPath(_BODY):
        raise ValueError("expected a new temporary line")
    # The carrier's unloaded nominal coordinates remain the welding dock pose.
    stage.GetPrimAtPath("/World/Carrier").GetAttribute("xformOp:translate").Set(Gf.Vec3d(*dock)/scale)
    pose = np.eye(4)
    pose[:3, 3] = dock
    show_carrier(pose)
    pipe = stage.GetPrimAtPath(fixture["block_path"])
    pipe.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*(start+[0., 0., fixture["initial_clearance_m"]]))/scale)
    body = UsdGeom.Xform.Define(stage, _BODY)
    body.AddTranslateOp().Set(Gf.Vec3d(*start)/scale)
    body.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateKinematicEnabledAttr(True)
    body.MakeInvisible()
    display = UsdGeom.Xform.Define(stage, _DISPLAY)
    display.AddTranslateOp().Set(Gf.Vec3d(*start)/scale)
    supports = []
    amber, blue, steel = (.98, .43, .045), (.032, .22, .34), (.28, .35, .39)
    # Forks fit inside the 310 mm opening between the two MiR100 saddles.
    rail = (.085, .042, .020)
    offset = (PIPE_RADIUS_M+rail[2]/2)/math.sqrt(2.)
    for side, y in (("Front", -.10), ("Rear", .10)):
        for face, sign in (("Left", -1), ("Right", 1)):
            name = "/"+side+face
            args = ((sign*offset, y, -offset), rail, amber, scale)
            _box(stage, _DISPLAY+name, *args, tilt=-45.*sign)
            prim = _box(stage, _BODY+name, *args, tilt=-45.*sign)
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001/scale)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
            supports.append(str(prim.GetPath()))
        _box(stage, _DISPLAY+"/"+side+"Fork", (.733, y, -.10), (1.65, .044, .038), steel, scale)
        _box(stage, _DISPLAY+"/"+side+"Cap", (0., y, -.08), (.172, .046, .019), blue, scale)
    _box(stage, _DISPLAY+"/Drive", (1.51, 0., -.098), (.19, .36, .14), blue, scale)
    _box(stage, _DISPLAY+"/Trim", (1.51, 0., -.041), (.202, .369, .012), amber, scale)
    origin = np.array([*SOURCE_XY, 0.])-PIPE_BASE_XYZ_M
    for name, p, size, color in (
            ("Foot", (2.10, 0., .132), (1.76, .68, .264), blue),
            ("Top", (2.10, 0., .274), (1.80, .70, .024), steel),
            ("GuideA", (2.10, -.13, .30), (1.72, .047, .042), steel),
            ("GuideB", (2.10, .13, .30), (1.72, .047, .042), steel),
            ("Bumper", (1.23, 0., .19), (.026, .68, .062), amber)):
        _box(stage, "/World/Feeder/"+name, origin+p, size, color, scale)
    lift = UsdGeom.Xform.Define(stage, "/World/Feeder/Lift")
    lift.AddTranslateOp()
    lift.AddScaleOp()
    _box(stage, "/World/Feeder/Lift/Column", (0., 0., .5), (.144, .232, 1.), steel, scale)
    show_infeed(stage, start)
    mark_lane(stage, SupplyRoute.waypoints)
    return dict(support_paths=supports, body_path=_BODY, dock_m=dock.tolist(), initial_fork_m=start.tolist(),
                fork_stroke_m=_REACH, lowering_m=_RISE+_CLEAR, powered_kinematic_fork=True)


def show_infeed(stage, measured):
    """Drive only render geometry from the measured, non-animated rigid body."""
    from pxr import Gf, UsdGeom
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    p = np.asarray(measured)
    stage.GetPrimAtPath(_DISPLAY).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*p)/scale)
    lift = stage.GetPrimAtPath("/World/Feeder/Lift")
    z = .304-PIPE_BASE_XYZ_M[2]
    lift.GetAttribute("xformOp:translate").Set(Gf.Vec3d(p[0]+1.51, p[1], z)/scale)
    lift.GetAttribute("xformOp:scale").Set(Gf.Vec3f(1., 1., p[2]-.16-z))


def camera(phase, u, center, vehicle):
    center, vehicle = np.asarray(center), np.asarray(vehicle)
    if phase in ("SUPPLY_TRANSPORT", "SUPPLY_DOCK"):
        return vehicle+[-1.52, -2.12, 1.25], vehicle+[.18, .01, -.12]
    near = _ease(u) if phase == "INFEED_EXTEND" else float(phase == "INFEED_LOWER")
    if phase == "INFEED_RETRACT":
        near = 1.-_ease(u)
    aim = center+[.0, .0, -.09]
    offset = np.array([-1.40, -2.05, .98]) + near*np.array([.37, 1.41, -.63])
    return aim+offset, aim
