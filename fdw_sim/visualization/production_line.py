"""Production sequence and live gates shared by the runner and audit tests."""
import math
import numpy as np

from ..cells.inspection.bead_disposition import run_disposition
from ..cells.inspection.bead_vision import summarize
from ..cells.inspection.sort_release import RACK_BY_VERDICT
from . import inspection_transfer as outbound, pipe_transfer, sort_transfer, tool_change, weld_trace
from .pipe_transfer_evidence import PipeTransferEvidence
from .sort_racks import RACKS, build_sort_racks


def sequence(feed, route):
    moves = outbound.durations(route.duration)
    groups = (
        ("SUPPLY", feed.durations),
        ("LOAD", pipe_transfer.DURATIONS),
        ("COUPLE", tool_change.DURATIONS),
        ("TRACE", weld_trace.DURATIONS),
        ("RETURN", outbound.EXCHANGE),
        ("RELEASE", {"UNCLAMP": 3.}),
        ("DELIVER", {p: t for p, t in moves.items() if p not in outbound.EXCHANGE}),
        ("CLEAR", {"WRIST_RESET": 18.}),
        ("VISION", {"RGB_SCAN": 0.}),
        ("SORT", dict(sort_transfer.DURATIONS, CLOSE_CONTACT=4.5)))
    return [(group, name, seconds) for group, phases in groups for name, seconds in phases.items()]


def wrist_return(q, limits):
    """Unwind J6 only after placing the tube, with 120 mm overhead clearance."""
    dest = np.array(q, dtype=float)
    dest[-1] -= math.tau
    if not np.all((limits[:, 0] <= dest) & (dest <= limits[:, 1])):
        raise ValueError("unwind position outside joint limits")
    return dest


def build_outputs(stage, material, base):
    from pxr import Gf, UsdGeom
    racks = build_sort_racks(stage, material)
    root = UsdGeom.Xformable(stage.GetPrimAtPath("/World/SortRacks"))
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    root.AddTranslateOp().Set(Gf.Vec3d(*base)/scale)
    root.AddRotateZOp().Set(90.)
    cache = UsdGeom.XformCache()
    for name, data in racks.items():
        center = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(data["root_path"])).ExtractTranslation()
        position = np.array(center)*scale
        if math.dist(position, base + outbound.TURN @ RACKS[name]) > 1e-6:
            raise ValueError("output rack placement error")
        data["center_stage_m"] = position.tolist()
    return racks


def decision(scan, part_id):
    """Only measured image data can select a rack. No requested verdict input."""
    if scan.get("part_id") != part_id or scan.get("valid") is not True or scan["closure_sector"] != 0:
        raise ValueError("invalid part or incomplete scan")
    evidence = summarize(scan["observations"])
    if any(scan.get(k) != v for k, v in evidence.items()):
        raise ValueError("measurement summary mismatch")
    batch = run_disposition([scan])
    result, = batch["results"]
    if result["part_id"] != part_id or not result["valid"]:
        raise ValueError("invalid disposition")
    destination = RACK_BY_VERDICT[result["verdict"]]
    if result["release_eligible"] != (destination == "SHIPPING"):
        raise ValueError("output permission mismatch")
    return dict(**result, rack=destination, quarantine_events=batch["quarantine_events"])


def check_rest(row, target, key):
    forces = row[key]
    if not (math.dist(row["center_m"], target) < .003 and max(row["pads_n"]) <= .01
            and min(sum(forces[:2]), sum(forces[2:])) > .01):
        raise ValueError(f"lost support on {key} or fingers still engaged")


def verify_result(result):
    if result["errors"] or not result["status"].startswith("PASSED_SIMULATED_"):
        raise ValueError(f"stage blocked: {result['errors']}")
    return result


class FeedingAudit:
    """Use the same 120 Hz transfer checks in world and receiver frames."""
    def __init__(self, dt, source, target, travel_z, base=None, rack=None):
        self.base, self.rack = base, rack
        self.audit = PipeTransferEvidence(dt, .25, .0525, .525, source, target, travel_z)

    def update(self, row):
        pos, axis, tcp = (np.asarray(row[k]) for k in ("center_m", "axis", "tcp_m"))
        other = row["other_n"]+sum(row["infeed_n"])+sum(row["clamp_n"])
        if self.rack:
            pos, axis, tcp = (outbound.TURN.T @ v for v in (pos-self.base, axis, tcp-self.base))
            start, end = row["target_n"], row["rack_n"][self.rack]
            other += sum(row["cradle_n"])+sum(row["source_n"])
        else:
            start, end = row["cradle_n"], row["source_n"]
            other += sum(row["target_n"])
        other += sum(sum(f) for name, f in row["rack_n"].items() if name != self.rack)
        if other > .01:
            raise ValueError("unexpected fixture contact")
        self.audit.update(row["phase"], pos, axis, tcp, *row["pads_n"], start, end, other)
        if self.audit.errors:
            raise ValueError(self.audit.errors)

    def before(self, phase):
        if phase == "LIFT":
            n = self.audit.window
            rows = np.asarray(self.audit.data.get("CLOSE_CONTACT", [])[-n:])
            history = np.asarray(self.audit.data.get("CLOSE_CONTACT", [])[-2*n:])
            if (len(history) != 2*n or not np.all(rows[:, 9:11] >= .24525)
                    or self.audit._min_mean(history[:, 9:11].min(axis=1)) < .24525):
                raise ValueError("lift blocked without continuous two-pad contact")
        if phase == "OPEN_RELEASE":
            self.audit.require_setdown()

    def finish(self):
        return verify_result(self.audit.result())
