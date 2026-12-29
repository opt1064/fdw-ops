"""Receiver-side sorting and direct physical reload of the amber rework rack."""
import math

import numpy as np

from . import inspection_transfer as delivery, pipe_transfer as transfer, sort_racks, sort_transfer as sort
from .inspection_evidence import InspectionEvidence
from .pipe_fixture import build_weld_jig


# Use the former left input buffer for rework. The wrist can change turns
# above this seat while empty and then reach the mobile cradle in one grasp.
RACKS = dict(SHIPPING=sort.RACKS["SHIPPING"], SHIPPING2=sort.RACKS["REWELD"],
             REJECT=sort.RACKS["REJECT"], REWELD=tuple(sort.SOURCES[2]))
RESET_DURATIONS = dict(EMPTY_TO_SEAT=8., WRIST_RESTORE=18., EMPTY_TO_DOCK=16.)
RELOAD_DURATIONS = dict(WRIST_RESTORE=18., PICK_APPROACH=3., PICK_CLOSE=4.5, PICK_LIFT=4.,
                        TO_AMR=16., AMR_LOWER=4., AMR_OPEN=4., AMR_CLEAR=3.)
_OPEN = math.radians(4)


def build_outputs(stage, material, base):
    from pxr import Gf, UsdGeom
    base = np.asarray(base, float)
    root = "/World/SortRacks"
    if (not stage.GetRootLayer().anonymous or UsdGeom.GetStageUpAxis(stage) != "Z"
            or stage.GetPrimAtPath(root) or base.shape != (3,) or not np.isfinite(base).all()):
        raise ValueError("expected a fresh Z-up experiment and finite receiver base")
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    frame = UsdGeom.Xform.Define(stage, root)
    frame.SetResetXformStack(True)
    frame.AddTranslateOp().Set(Gf.Vec3d(*base)/scale)
    frame.AddRotateZOp().Set(90.)
    cache = UsdGeom.XformCache()
    racks = {}
    for name, center in RACKS.items():
        path = root+"/"+name
        rack = build_weld_jig(stage, path, center, physical=True, material=material)
        label = "SHIPPING" if name == "SHIPPING2" else name
        for part in ("Base", "FrontStop", "RearStop"):
            prim = UsdGeom.Gprim.Get(stage, path+"/"+part)
            prim.CreateDisplayColorAttr().Set([Gf.Vec3f(*sort_racks.PAINT[label])])
        sort_racks._placard(stage, rack, label, scale, material)
        point = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation()
        position = np.array(point)*scale
        if not math.dist(position, base + delivery.TURN @ center) < 1e-6:
            raise ValueError("output rack placement error")
        rack["center_stage_m"] = position.tolist()
        racks[name] = rack
    return racks


def _solve(model, seed, points):
    tool = model.terminal_to_flange @ model.flange_to_tcp
    return delivery._solve(model, seed, tool, (
        delivery.change.pose(delivery.APPROACH, p + [0, 0, delivery.TCP_Z_M]) for p in points))


def plan_sort(model, name):
    if name not in RACKS:
        raise ValueError("unknown output")
    original = "REWELD" if name == "SHIPPING2" else name
    path = sort.plan(model, [dict(rack=original)])[0]
    if name == "REWELD":
        target = np.asarray(RACKS[name])
        high = target+[0, 0, .153]
        path["CARRY"] = _solve(model, path["CLEAR_BENCH"][-1],
                               np.linspace(sort.SEAT+[0, 0, .153], high, 301))
        path["LOWER"] = _solve(model, path["CARRY"][-1],
                               np.linspace(high, target-[0, 0, .001], 161))
        path["RETRACT_OPEN"] = path["LOWER"][::-1]
    return path


def _same(a, b):
    if not np.max(np.abs(a-b)) < 1.e-4:
        raise ValueError("discontinuous receiver path")


def plan_return(model, sorting, paths, rework=False):
    """Return (phase, seconds, sample) legs. sample(u) yields arm and jaw targets."""
    durations = RELOAD_DURATIONS if rework else RESET_DURATIONS
    start = sorting["RETRACT_OPEN"][-1]
    samples = {}
    if rework:
        park = start
    else:
        bridge = _solve(model, sorting["CARRY"][0], np.linspace(
            sort.SEAT+[0, 0, .153], sort.SEAT+[0, 0, .12], 41))
        park = bridge[-1]

        def empty(u):
            path, t = (sorting["CARRY"][::-1], u*8/7) if u < 7/8 else (bridge, u*8-7)
            return transfer.command({"CARRY": path}, "CARRY", t)[0], _OPEN

        samples["EMPTY_TO_SEAT"] = empty
        samples["EMPTY_TO_DOCK"] = lambda u: (delivery.command(paths, "TO_INSPECTION", 1-u, None)[0], _OPEN)
    restored = park.copy()
    restored[-1] += math.tau
    if not np.all((restored >= model.limits[:, 0]) & (restored <= model.limits[:, 1])):
        raise ValueError("wrist restore outside joint limits")
    samples["WRIST_RESTORE"] = lambda u: (park+(restored-park)*transfer.smooth(u/.93), _OPEN)

    if rework:
        seat = np.asarray(RACKS["REWELD"])
        high = seat+[0, 0, .153]
        pick = _solve(model, restored, np.linspace(high, seat, 161))
        clear = paths["TO_INSPECTION"][0][::-1]
        corner = model.predict(clear[0])[1][:3, 3]-[0, 0, delivery.TCP_Z_M]
        t = np.linspace(0., 1., 1001)[:, None]
        across = _solve(model, restored, high+t*(corner-high)+4*t*(1-t)*[0., .32, 0.])
        _same(across[-1], clear[0])
        pickup = dict(PICK_APPROACH=pick, PICK_LIFT=pick[::-1], AMR_LOWER=paths["AMR_LOWER"],
                      AMR_CLEAR=paths["AMR_CLEAR"])

        def command(phase, u):
            if phase == "TO_AMR":
                leg, u = (across, u/.75) if u < .75 else (clear, (u-.75)/.25)
                return delivery.command({"TO_AMR": leg}, phase, u, None)
            if phase == "PICK_CLOSE":
                u = min(1., u*durations[phase]/4.)
            hold = pick[-1] if phase == "PICK_CLOSE" else pickup["AMR_LOWER"][-1]
            return delivery.command(pickup, phase, u, hold)

        for phase in list(durations)[1:]:
            samples[phase] = lambda u, p=phase: command(p, u)

    legs = [(phase, seconds, samples[phase]) for phase, seconds in durations.items()]
    last = np.r_[start, _OPEN]
    for _, _, sample in legs:
        q, jaw = sample(0.)
        _same(last, np.r_[q, jaw])
        q, jaw = sample(1.)
        last = np.r_[q, jaw]
    _same(last, np.r_[paths["UNLOAD_APPROACH"][0], _OPEN])
    return legs


class ReturnAudit:
    """Validate the measured rework pickup and setdown before AMR departure."""

    def __init__(self, dt, base, mobile_seat):
        self.base = np.asarray(base, float)
        self.dock = np.asarray(mobile_seat, float)
        self.evidence = InspectionEvidence(dt, RACKS["REWELD"], self.dock)
        self.steps = {}

    def before(self, phase):
        if phase == "PICK_LIFT":
            self.evidence.require_pick()
        elif phase == "AMR_OPEN":
            self.evidence.require_release()

    def update(self, row):
        phase = row["phase"]
        if not self.steps or phase != next(reversed(self.steps)):
            if phase != next(iter(list(RELOAD_DURATIONS)[len(self.steps):]), None):
                raise ValueError("out-of-order rework return")
            self.steps[phase] = 0
        self.steps[phase] += 1
        local = dict(row)
        for key in ("center_m", "tcp_m", "cradle_m"):
            local[key] = delivery.TURN.T @ (np.asarray(row[key])-self.base)
        local["axis"] = delivery.TURN.T @ row["axis"]
        local["yaw_rad"] = row["yaw_rad"]-math.pi/2
        if not math.dist(local["cradle_m"], self.dock) < .001:
            raise ValueError("AMR missing at rework dock")
        other = (row["other_n"]+sum(row["infeed_n"])+sum(row["clamp_n"])+sum(row["source_n"])
                 +sum(sum(row["rack_n"][k]) for k in RACKS if k != "REWELD"))
        if not 0. <= other <= .01:
            raise ValueError("unexpected rework fixture contact")
        # Wrist restoration is the stationary open-jaw part of the approach.
        local.update(phase="PICK_APPROACH" if phase == "WRIST_RESTORE" else phase,
                     source_n=row["rack_n"]["REWELD"], other_n=other)
        self.evidence.update(local)
        if self.evidence.errors:
            raise ValueError(self.evidence.errors)

    def finish(self):
        self.evidence.require_departure()
        report = self.evidence._audit()
        report.update(status="PASSED_SIMULATED_REWORK_RELOAD", steps=self.steps,
                      frame="receiver", source_rack="REWELD", destination="AMR")
        return report
