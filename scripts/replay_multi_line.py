"""Recheck one multi-pipe experiment from its phase traces and RGB exposures."""
import argparse
import gzip
from itertools import groupby
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fdw_sim.cells.material.traffic import StaticObstacle, blocked_obstacle_ids
from fdw_sim.visualization import multi_line as batch, multi_motion as motion, multi_supply as supply
from fdw_sim.visualization import inspection_transfer as delivery, pipe_transfer, sort_transfer
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization.line_camera import _calibrate, replay_scan
from fdw_sim.visualization.line_welding import _profile
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
from fdw_sim.visualization.pipe_lift import seated_center
from fdw_sim.visualization.production_line import FeedingAudit, check_rest, decision
from scripts import replay_production_line as line
from scripts.replay_production_line import BASE, DT, SEAT, _match


PARTS = tuple(batch.GAPS)


def _schedule(report, feed, route):
    """Reconstruct all phase boundaries, including zero-duration camera stops."""
    physics = report["physics"]
    steps = physics["completed_physics_steps"]
    if (report["dt_sec"] != DT or physics["manual_step_failed"] is not False
            or physics["physics_step_backend"] != "direct_physx_simulate_fetch"
            or physics["explicit_physics_time_sec"] != steps*DT):
        raise ValueError("inconsistent physics summary")
    _match(batch.finish(report, steps), report["summary"], "summary")
    plan, cursor = [], 0
    for turn, cycle in enumerate(report["cycles"], 1):
        part = cycle["part_id"]
        index = PARTS.index(part)
        phases = batch.processing(feed, route, index, cycle["attempt"], supply.INDEX_SEC)
        if cycle["decision"]["verdict"] == "REWORK":
            phases.extend(("RELOAD", p, t) for p, t in motion.RELOAD_DURATIONS.items())
            phases.append(("BACK", "BACK_LOADED", route.duration))
        elif index+1 < len(PARTS):
            phases.extend(("RESET", p, t) for p, t in motion.RESET_DURATIONS.items())
            phases.extend([("BACK", "BACK_EMPTY", route.duration), ("BACK", "BACK_STOCK", feed.duration)])
        for group, phase, duration in phases:
            if group == "VISION" and cycle["scan_step"] != cursor:
                raise ValueError("scan outside inspection stop")
            end = cursor+round(duration/DT)
            plan.append(dict(cycle=turn, part_id=part, group=group, phase=phase, begin=cursor, end=end))
            cursor = end
    _match(plan, report["sequence"], "sequence")
    return plan


def _check_envelope(nav, bays, parking_margin):
    # Includes the fork toes at full extension, both bank stops, pipes and bed.
    x, y = supply.SOURCE_XY
    width = (supply.COUNT-1)*supply.PITCH_M+.351
    bed = StaticObstacle("supply bank", x-.101, x+3.001, y-width, y+width)
    for item in nav["obstacles"]:
        obstacle = StaticObstacle(**item)
        if (bed.xmin <= obstacle.xmax and bed.xmax >= obstacle.xmin
                and bed.ymin <= obstacle.ymax and bed.ymax >= obstacle.ymin):
            raise ValueError(f"supply bank overlaps {obstacle.obstacle_id}")
    parked = bed.inflated(parking_margin)
    if any(parked.xmin <= bx <= parked.xmax and parked.ymin <= by <= parked.ymax for bx, by in bays):
        raise ValueError("supply bank obstructs parking bay")
    for lo, hi in ((bed.ymin, bed.ymax), (bed.ymax, bed.ymin)):
        if blocked_obstacle_ids((bed.xmin, lo), (bed.xmax, hi), [], bounds=nav["bounds"],
                                convex_boundary=nav["boundary_polygon"]):
            raise ValueError("supply bank outside workshop")


def _layout(report, mobile):
    _match(batch.GAPS, report["synthetic_gaps_deg"], "optical controls")
    _match(PIPE_BASE_XYZ_M, report["stage_origin_m"], "stage origin")
    _match(mobile.tolist(), report["mobile_seat_m"], "carrier")
    _match(BASE.tolist(), report["station"]["base_m"], "inspection base")
    _match(SEAT.tolist(), report["station"]["seat_m"], "inspection seat")
    outputs, forks, fixtures = report["outputs"], report["feeders"], report["fixtures"]
    if (set(outputs) != set(motion.RACKS) or len(forks) != len(PARTS) or len(fixtures) != len(PARTS)
            or report["automatic_rework"] is not True or report["max_repair_passes"] != 1
            or any(report[k] is not False for k in ("physical_rotation_verified", "wheel_physics_verified",
                                                     "real_weld_quality_verified", "physical_shipment_verified"))):
        raise ValueError("invalid rack, feeder or simulation scope")
    labels = ("FrontLeft", "FrontRight", "RearLeft", "RearRight")
    jig = fixtures[0]["jig"]
    for seat in (jig, report["cradle"], report["station"], *outputs.values()):
        if (seat["physical"] is not True or seat["pipe_radius_m"] != .0525 or seat["pipe_length_m"] != .525
                or seat["support_paths"] != [seat["root_path"]+"/"+side for side in labels]):
            raise ValueError("invalid support geometry")
    for slot, coords in motion.RACKS.items():
        rack = outputs[slot]
        _match("/World/SortRacks/"+slot, rack["root_path"], "rack identity")
        _match((BASE+delivery.TURN @ coords).tolist(), rack["center_stage_m"], "rack position")
    starts = supply.fork_centers(mobile, 0, "INFEED_SETTLE", 0.)
    for i, (part, body, fork) in enumerate(zip(PARTS, fixtures, forks)):
        _match(starts[i].tolist(), fork["initial_fork_m"], "initial fork")
        name = "/World/Infeed"+(str(i) if i else "")
        if (body["block_path"] != "/World/"+part or fork["block_path"] != body["block_path"]
                or body["mass_kg"] != .25 or body["gravity_m_s2"] != 9.81
                or body["pipe_attachment"] is not False or body["pipe_pose_writes_during_test"] is not False
                or fork["body_path"] != name or fork["support_paths"] != [name+"/"+side for side in labels]
                or body["support_paths"] != jig["support_paths"]
                or body["target_support_paths"] != (report["cradle"]["support_paths"]
                +report["station"]["support_paths"]+report["clamps"]["pad_paths"]+fork["support_paths"]
                +[p for slot in motion.RACKS for p in outputs[slot]["support_paths"]])):
            raise ValueError("invalid pipe identity, attachment or contact channels")


def _rows(path, segment):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for step in range(segment["begin"]+1, segment["end"]+1):
            raw = stream.readline()
            if not raw:
                raise ValueError(f"missing sample at step {step}")
            row = json.loads(raw)
            if (row["group"] != segment["group"] or row["phase"] != segment["phase"]
                    or row["time_s"] != step*DT):
                raise ValueError(f"unexpected phase or time at step {step}")
            yield step, row
        if stream.readline():
            raise ValueError(f"extra telemetry after step {segment['end']}")


def _vector(values, n, *, forces=False):
    if len(values) != n or any(type(x) not in (float, int) or not math.isfinite(x)
                               or (forces and x < 0.) for x in values):
        raise ValueError("invalid pose or force data")


class _Custody:
    """Keep the last measured pose by body ID, including across active part changes."""
    def __init__(self, outputs, mobile, feed, route):
        self.outputs, self.mobile, self.feed, self.route = outputs, mobile, feed, route
        self.last, self.arms, self.occupied = {}, {}, {}
        self.carrier = feed.sample("INFEED_SETTLE", 0.)

    def _pipe(self, part, data):
        pos, axis = data["center_m"], data["axis"]
        _vector(pos, 3)
        _vector(axis, 3)
        _vector(data["pads_n"], 2, forces=True)
        before, orientation = self.last.get(part, (pos, axis))
        if (math.dist(before, pos) > 1.55*DT or math.dist(orientation, axis) > .1
                or abs(math.hypot(*axis)-1.) > .001):
            raise ValueError(f"discontinuous or invalid pose of {part}")
        self.last[part] = pos, axis

    def _transport(self, row, u):
        phase = row["phase"]
        if row["group"] == "SUPPLY":
            self.carrier = self.feed.sample(phase, u)
        elif phase == "TRANSPORT":
            self.carrier = self.route.sample(u*self.route.duration)
        elif phase in ("BACK_LOADED", "BACK_EMPTY"):
            self.carrier = self.route.sample((1.-u)*self.route.duration)
        elif phase == "BACK_STOCK":
            self.carrier = self.feed.sample("SUPPLY_TRANSPORT", 1.-u)
        x, y, yaw = self.carrier
        expected = [x-PIPE_BASE_XYZ_M[0], y-PIPE_BASE_XYZ_M[1], self.mobile[2]]
        if not (math.dist(row["cradle_m"], expected) <= .001
                and abs(math.remainder(row["yaw_rad"]-yaw, math.tau)) <= .001):
            raise ValueError("MiR100 departed from route")

    def update(self, row, part, step, u):
        group, phase, i = row["group"], row["phase"], PARTS.index(part)
        for key in ("q_rad", "receiver_rad"):
            q = row[key]
            _vector(q, 6)
            if any(abs(a-b) > .1 for a, b in zip(q, self.arms.get(key, q))):
                raise ValueError(f"discontinuous {key}")
            self.arms[key] = q
        _vector(row["tcp_m"], 3)
        self._transport(row, u)
        self._pipe(part, row)
        racks = row["rack_n"]
        if racks.keys() != motion.RACKS.keys() or not 0. <= row["other_n"] <= .01:
            raise ValueError("missing rack or unexpected contact")
        rails = [row[k] for k in ("source_n", "cradle_n", "target_n", "clamp_n", "infeed_n")]
        for forces in (*rails, *racks.values()):
            _vector(forces, 4, forces=True)
        if group not in ("SORT", "RESET", "RELOAD", "BACK") and any(max(f) > .01 for f in racks.values()):
            raise ValueError("premature rack contact")
        forks = row["forks_m"]
        supply.check_forks(forks, self.mobile, i, phase if group in ("INDEX", "SUPPLY") else "SUPPLY_DOCK", u)
        if group == "SUPPLY":
            _match(forks[i], row["infeed_m"], "active fork")
        elif group == "INDEX":
            supply.check_waiting(row["center_m"], row["axis"], row["infeed_n"], forks[i], step)
            if max(row["pads_n"]+sum(rails[:-1], [])) > .01:
                raise ValueError("foreign contact while indexing")
        elif phase == "BACK_LOADED":
            batch.back_loaded(row)
        elif group in ("RESET", "BACK"):
            slot = next((k for k, v in self.occupied.items() if v == part), None)
            if slot is None or max(sum(rails, [])+[sum(v) for k, v in racks.items() if k != slot]) > .01:
                raise ValueError("empty return with incorrect custody")
            batch.check_parked(row["center_m"], row["axis"], row["pads_n"], racks[slot],
                               self.outputs[slot]["center_stage_m"])
        if set(row["idle"]) != set(PARTS)-{part}:
            raise ValueError("incomplete idle pipe evidence")
        for other, data in row["idle"].items():
            j = PARTS.index(other)
            self._pipe(other, data)
            _match(forks[j], data["fork_m"], "idle fork")
            _vector(data["support_n"], 4, forces=True)
            slot = data["slot"]
            if max(data["pads_n"]) > .01:
                raise ValueError("unexpected grasp of idle pipe")
            if j > i and slot is None:
                supply.check_waiting(data["center_m"], data["axis"], data["support_n"], forks[j], step)
            elif j < i and self.occupied.get(slot) == other:
                batch.check_parked(data["center_m"], data["axis"], data["pads_n"], data["support_n"],
                                   self.outputs[slot]["center_stage_m"])
            else:
                raise ValueError("idle pipe stored at wrong location")


def _vision(cycle, clear, camera, directory, strips):
    for row in clear:
        check_rest(row, SEAT, "target_n")
        if max(row["infeed_n"]+row["clamp_n"]+row["source_n"]+row["cradle_n"]) > .01:
            raise ValueError("foreign contact before camera scan")
    wrist = np.subtract(clear[-1]["receiver_rad"], clear[0]["receiver_rad"])
    if np.linalg.norm(wrist+[0., 0., 0., 0., 0., math.tau]) > .03:
        raise ValueError("incomplete wrist reset")
    cal, scan = cycle["calibration"], cycle["scan"]
    pose = np.asarray(cal["measured_pipe_pose_m"])
    if (camera != "/World/InspectionBench/Head/Camera" or scan["pipe_path"] != cycle["pipe_path"]
            or scan["visual_seam_rotation"] is not True or scan["physical_rotation_verified"] is not False
            or not math.isclose(cal["focal_px"], 65./20.955*960, rel_tol=1e-6)
            or math.dist(pose[:3, 3], clear[-1]["center_m"]) > 1e-8
            or math.dist(pose[:3, 1], clear[-1]["axis"]) > 1e-8):
        raise ValueError("camera calibration or pipe identity mismatch")
    _match(_calibrate(np.asarray(cal["camera_to_scene"]), pose, cal["focal_px"], camera), cal, "calibration")
    replay_scan(scan, cal, directory, strips=strips)
    order = decision(scan, cycle["part_id"])
    _match(order, cycle["decision"], "measured disposition")
    return order


def _weld(cycle, rows):
    gap = batch.GAPS[cycle["part_id"]]
    repair = cycle["attempt"] == 2
    expected = line._welding(dict(cycle, fixture={"block_path": cycle["pipe_path"]},
                                  synthetic_gap_deg=0 if repair else gap), rows)
    if repair:
        missing = (len(_profile(0.)[2])-len(_profile(gap)[2]))//4
        expected.update(repair=True, prior_synthetic_gap_deg=float(gap), retained_original_bead=True,
                        repair_quads=missing)
    _match(expected, cycle["welding"], "welding")


def replay(path, *, strips=False):
    path = Path(path)
    with path.open(encoding="utf8") as stream:
        report = json.load(stream)
    if report["status"] != "PASSED_SIMULATED_MULTI_LINE" or report["errors"]:
        raise ValueError("multi-pipe run did not complete")
    feed, route = supply.SupplyRoute(), InspectionRoute()
    plan = _schedule(report, feed, route)
    mobile = seated_center(report["deck"]["height_m"])
    _layout(report, mobile)
    _match(feed.audit(report["survey"]), report["supply_route"], "supply route")
    _check_envelope(report["survey"]["navigation"], report["survey"]["bays"],
                    report["supply_route"]["obstacle_inflation_m"])
    _match(route.audit(report["survey"]), report["route"], "inspection route")
    state = _Custody(report["outputs"], mobile, feed, route)
    events, tools = [], {}
    # Keep only one motion group plus the short tool-change sequence in memory.
    groups = groupby(enumerate(plan), key=lambda s: (s[1]["cycle"], s[1]["group"]))
    for (turn, group), segments in groups:
        cycle = report["cycles"][turn-1]
        part = cycle["part_id"]
        _match("/World/"+part, cycle["pipe_path"], "active pipe")
        rows = []
        for number, segment in segments:
            if group == "VISION":
                continue
            trace = path.with_suffix(".ticks")/f"{number:04d}.jsonl.gz"
            for step, row in _rows(trace, segment):
                u = (step-segment["begin"])/(segment["end"]-segment["begin"])
                state.update(row, part, step, u)
                rows.append(row)
            if group == "SUPPLY":
                inbound = feed.check(rows, mobile, DT)
        if group == "SUPPLY":
            _match(inbound, cycle["supply"], "supply")
        elif group == "LOAD":
            audit = FeedingAudit(DT, mobile, pipe_transfer.TARGET, pipe_transfer.TRAVEL_Z)
            _match(line._transfer(rows, audit), cycle["loading"], "loading")
        elif group in ("COUPLE", "TRACE", "RETURN", "RELEASE"):
            tools[group] = rows
            if group == "RELEASE":
                _match(line._tools(tools), cycle["coupling"], "tool exchange")
                _weld(cycle, tools["TRACE"])
                tools.clear()
        elif group == "DELIVER":
            _match(line._delivery(rows), cycle["delivery"], "inspection delivery")
        elif group == "CLEAR":
            clear = rows
        elif group == "VISION":
            directory = path.with_suffix(".rgb")/f"{turn:02d}"
            order = _vision(cycle, clear, report["station"]["camera_path"], directory, strips)
            slot = batch.slot_for(order, part, state.occupied)
            _match(slot, cycle["slot"], "available rack")
            events.append(dict(part_id=part, attempt=cycle["attempt"], verdict=order["verdict"], slot=slot,
                               score=order["score"], gap_deg=cycle["scan"]["gap_deg"]))
        elif group == "SORT":
            dest = motion.RACKS[slot]
            audit = FeedingAudit(DT, sort_transfer.SEAT, dest, sort_transfer.TRAVEL_Z, BASE, slot)
            _match(line._transfer(rows, audit), cycle["sorting"], "sorting")
            state.occupied[slot] = part
        elif group == "RELOAD":
            audit = motion.ReturnAudit(DT, BASE, mobile)
            _match(line._transfer(rows, audit), cycle["rework_pickup"], "rework pickup")
            if state.occupied.pop("REWELD") != part:
                raise ValueError("rework pickup changed pipe identity")
        elif group == "BACK" and rows[0]["phase"] == "BACK_LOADED":
            drift = max(math.dist(r["cradle_m"], r["center_m"]) for r in rows)
            _match(drift, cycle["max_rework_drift_m"], "return drift")
    _match(state.occupied, report["occupancy"], "terminal occupancy")
    return dict(**report["summary"], events=events, occupancy=state.occupied,
                sensor_input="strips" if strips else "full RGB",
                verified_sectors=sum(len(c["scan"]["observations"]) for c in report["cycles"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--strips", action="store_true", help="use seven-row camera crops plus closure images")
    args = parser.parse_args()
    print(json.dumps(replay(args.report, strips=args.strips), indent=2, allow_nan=False))
