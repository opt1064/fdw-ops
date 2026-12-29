"""Audit a parallel run by joining its physics clock, overlapping phase logs and RGB exposures."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fdw_sim.visualization import multi_line as batch, multi_motion as motion, multi_supply as supply
from fdw_sim.visualization import parallel_line as schedule, parallel_metrics, pipe_transfer, sort_transfer
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization.parallel_fleet import Fleet, ROOT_B
from fdw_sim.visualization.parallel_vision import SAMPLE_TICKS, SCAN_TICKS
from fdw_sim.visualization.pipe_lift import seated_center
from fdw_sim.visualization.production_line import FeedingAudit, check_rest
from scripts import replay_multi_line as multi, replay_production_line as line
from scripts.replay_multi_line import PARTS, _vector
from scripts.replay_production_line import BASE, DT, SEAT, _match


def _schedule(report, fleet, route):
    plan = schedule.plan(fleet, route)
    _match(plan, report["sequence"], "sequence")
    cycles, physics = report["cycles"], report["physics"]
    schedule.validate_results(cycles, report["occupancy"])
    for c in cycles:
        _match("/World/"+c["part_id"], c["pipe_path"], "pipe identity")
    for s in plan:
        if s["group"] == "VISION":
            _match(s["end"], cycles[s["cycle"]-1]["scan_step"], "inspection closure")
    steps = max(s["end"] for s in plan)
    if (report["dt_sec"] != DT or physics["manual_step_failed"] is not False
            or physics["physics_step_backend"] != "direct_physx_simulate_fetch"
            or physics["completed_physics_steps"] != steps
            or physics["explicit_physics_time_sec"] != steps*DT):
        raise ValueError("incomplete parallel physics record")
    if "capture" in report:
        cap = report["capture"]
        if (cap["complete"] is not True or cap["missing_or_incomplete"] != [] or cap["error"] is not None
                or not 0 < cap["fps"] <= 1/DT or cap["saved"] != cap["expected"]
                or cap["saved"] != steps // round(1/(cap["fps"]*DT))):
            raise ValueError("inconsistent capture summary")
    _match(parallel_metrics.analyze(plan, cycles), report["summary"], "summary")
    return plan


def _layout(report, fleet, route, mobile):
    # Check the four additional force channels before delegating the common
    # single-carrier layout. Never discard an unexpected support channel.
    first = report["cradle"]
    _match("/World/Carrier/Cradle", first["root_path"], "first cradle")
    second = dict(first, root_path=ROOT_B+"/Cradle")
    for key in ("support_paths", "collider_paths"):
        second[key] = [p.replace("/World/Carrier/", ROOT_B+"/", 1) for p in first[key]]
    _match(second, report["cradle_b"], "second cradle")
    bodies = []
    for body in report["fixtures"]:
        paths = body["target_support_paths"]
        _match(second["support_paths"], paths[-4:], "second cradle channels")
        bodies.append(dict(body, target_support_paths=paths[:-4]))
    multi._layout(dict(report, fixtures=bodies), mobile)
    survey = report["survey"]
    _match(fleet.feeds[0].audit(survey), report["supply_route"], "supply route")
    multi._check_envelope(survey["navigation"], survey["bays"], report["supply_route"]["obstacle_inflation_m"])
    _match(route.audit(survey), report["route"], "inspection route")
    _match(fleet.audit, report["fleet_plan"], "two-carrier survey")


def _frames(path, plan):
    """Read each tick exactly once, including empty returns without a part file."""
    starts = defaultdict(list)
    for i, s in enumerate(plan):
        starts[s["begin"]+1].append((i, s))
    active = {}
    with gzip.open(path.with_suffix(".world.gz"), "rt", encoding="utf8") as stream:
        for step in range(1, 1+max(s["end"] for s in plan)):
            raw = stream.readline()
            if not raw:
                raise ValueError(f"missing world sample at step {step}")
            world = json.loads(raw)
            _match(step, world["step"], "world step")
            for i, s in starts.get(step, ()):
                file = path.with_suffix(".ticks")/f"{i:04d}.jsonl.gz"
                active[i] = (s, None if schedule.vacant(s) else multi._rows(file, s))
            rows, segments = {}, []
            for i, (s, stream_rows) in list(active.items()):
                segments.append(s)
                if stream_rows is not None:
                    tick, row = next(stream_rows)
                    if tick != step or s["part_id"] in rows:
                        raise ValueError("duplicate or out-of-sync phase telemetry")
                    rows[s["part_id"]] = row
                if step == s["end"]:
                    # Advance through the phase reader's end-of-file check.
                    if stream_rows is not None and next(stream_rows, None) is not None:
                        raise ValueError("extra phase row")
                    del active[i]
            yield step, world, segments, rows
        if stream.readline():
            raise ValueError("extra world sample")


def _pose(xyzyaw):
    _vector(xyzyaw, 4)
    x, y, z, yaw = xyzyaw
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0., x], [s, c, 0., y], [0., 0., 1., z], [0., 0., 0., 1.]])


class _World(multi._Custody):
    """Cross-check the per-part observations against the one shared scene."""
    def __init__(self, outputs, mobile, fleet, route):
        super().__init__(outputs, mobile, fleet.feeds[0], route)
        self.fleet = fleet
        self.bank = 0

    def update(self, step, world, segments, rows):
        for key in ("q_rad", "receiver_rad"):
            q = world[key]
            _vector(q, 6)
            if any(abs(a-b) > .1 for a, b in zip(q, self.arms.get(key, q))):
                raise ValueError(f"discontinuous {key} at step {step}")
            self.arms[key] = q
        a, b = world["carriers"]
        self.carrier = schedule.drive_a(segments, step, self.carrier, self.feed, self.route)
        self.fleet.check(step*DT, _pose(a), _pose(b), self.carrier, self.mobile)
        phase, u = "SUPPLY_DOCK", 1.
        for s in segments:
            if s["group"] in ("INDEX", "SUPPLY"):
                self.bank = PARTS.index(s["part_id"])
                phase, u = s["phase"], (step-s["begin"])/(s["end"]-s["begin"])
        forks = world["forks_m"]
        supply.check_forks(forks, self.mobile, self.bank, phase, u)
        if set(world["tubes"]) != set(PARTS):
            raise ValueError("incomplete pipe observations")
        for i, part in enumerate(PARTS):
            tube = world["tubes"][part]
            self._pipe(part, tube)
            if part in rows:
                row = rows[part]
                if (tube["kind"] != "active" or tube["support_n"] != [] or tube["slot"] is not None
                        or any(row[k] != tube[k] for k in ("center_m", "axis", "pads_n"))
                        or any(row[k] != world[k] for k in self.arms)):
                    raise ValueError(f"scene and phase disagree for {part} at step {step}")
                self._contacts(row, part, step, forks[i])
            else:
                self._idle(tube, part, step, forks[i])
        for s in segments:
            if not schedule.vacant(s):
                row = rows[s["part_id"]]
                carrier = b if s["carrier"] == "B" else a
                if row["cradle_m"] != carrier[:3] or row["yaw_rad"] != carrier[3]:
                    raise ValueError("phase reported a different carrier pose")

    def _idle(self, tube, part, step, fork):
        center, axis, pads = tube["center_m"], tube["axis"], tube["pads_n"]
        loads, slot = tube["support_n"], tube["slot"]
        _vector(loads, 4, forces=True)
        if max(pads) > .01:
            raise ValueError("unexpected grasp of idle pipe")
        if tube["kind"] == "parked" and self.occupied.get(slot) == part:
            batch.check_parked(center, axis, pads, loads, self.outputs[slot]["center_stage_m"])
        elif (tube["kind"] == "waiting" and slot is None and PARTS.index(part) > self.bank
              and part not in self.occupied.values()):
            supply.check_waiting(center, axis, loads, fork, step)
        else:
            raise ValueError(f"incorrect custody for idle pipe {part}")

    def _contacts(self, row, part, step, fork):
        group, racks = row["group"], row["rack_n"]
        _vector(row["tcp_m"], 3)
        if racks.keys() != motion.RACKS.keys() or not 0. <= row["other_n"] <= .01:
            raise ValueError("missing rack or unexpected contact")
        rails = [row[k] for k in ("source_n", "cradle_n", "target_n", "clamp_n", "infeed_n")]
        for forces in (*rails, *racks.values(), row["other_cradle_n"]):
            _vector(forces, 4, forces=True)
        if max(row["other_cradle_n"]) > .01:
            raise ValueError("unexpected support by the other carrier")
        if group not in ("SORT", "RESET", "RELOAD") and any(max(f) > .01 for f in racks.values()):
            raise ValueError("unexpected rack contact")
        if group in ("SUPPLY", "INDEX"):
            _match(fork, row["infeed_m"], "active fork")
        if group == "INDEX":
            supply.check_waiting(row["center_m"], row["axis"], row["infeed_n"], fork, step)
            if max(row["pads_n"]+sum(rails[:-1], [])) > .01:
                raise ValueError("foreign contact while indexing")
        elif group == "VISION":
            check_rest(row, SEAT, "target_n")
            if max(rails[0]+rails[1]+rails[3]+rails[4]) > .01:
                raise ValueError("unexpected support during inspection")
        elif group == "RESET":
            slot = next((k for k, v in self.occupied.items() if v == part), None)
            if slot is None or max(sum(rails, [])+[sum(v) for k, v in racks.items() if k != slot]) > .01:
                raise ValueError("wrong rack during receiver return")
            batch.check_parked(row["center_m"], row["axis"], row["pads_n"], racks[slot],
                               self.outputs[slot]["center_stage_m"])


def _vision(cycle, clear, rows, camera, directory, strips):
    scan = cycle["scan"]
    _match(list(SAMPLE_TICKS), scan["sample_ticks"], "exposure ticks")
    if len(rows) != SCAN_TICKS or not 0. <= scan["max_spin_correction_deg"] <= .5:
        raise ValueError("invalid scan duration or spin correction")
    drift = max(math.dist(r["center_m"], rows[0]["center_m"]) for r in rows)
    chord = max(math.dist(r["axis"], rows[0]["axis"]) for r in rows)
    if drift > .00005 or chord > .001:
        raise ValueError("inspection pipe drift exceeded calibration limits")
    _match(drift, scan["max_center_drift_m"], "inspection center drift")
    _match(2*math.asin(.5*chord), scan["max_axis_drift_rad"], "inspection axis drift")
    # The parallel camera calibrates on the first scan tick. The common
    # checker anchors calibration to the last supplied wrist-clearance row.
    return multi._vision(cycle, clear+rows[:1], camera, directory, strips)


class _Passes:
    """Accumulate only unfinished checks, independently for each simultaneous part."""
    def __init__(self, report, state, path, strips):
        self.report, self.state, self.path, self.strips = report, state, path, strips
        self.buffers = defaultdict(lambda: defaultdict(list))
        self.ends = {(s["cycle"], s["group"]): s["end"] for s in report["sequence"]
                     if not schedule.vacant(s)}
        self.events = []

    def update(self, step, s, row):
        turn, group, part = s["cycle"], s["group"], s["part_id"]
        if group in ("INDEX", "RESET"):
            return
        groups = self.buffers[turn]
        groups[group].append(row)
        cycle = self.report["cycles"][turn-1]
        mobile = self.state.mobile
        if group == "SUPPLY" and step == s["end"]:
            feed = self.state.fleet.feeds[PARTS.index(part)]
            inbound = feed.check(groups[group], mobile, DT)
        if step != self.ends[turn, group] or group in ("COUPLE", "TRACE", "RETURN", "CLEAR"):
            return
        rows = groups.pop(group)
        if group == "SUPPLY":
            _match(inbound, cycle["supply"], "supply")
        elif group == "LOAD":
            audit = FeedingAudit(DT, mobile, pipe_transfer.TARGET, pipe_transfer.TRAVEL_Z)
            _match(line._transfer(rows, audit), cycle["loading"], "loading")
        elif group == "RELEASE":
            _match(line._tools(dict(groups, RELEASE=rows)), cycle["coupling"], "tool exchange")
            multi._weld(cycle, groups["TRACE"])
            groups.clear()
        elif group == "DELIVER":
            _match(line._delivery(rows), cycle["delivery"], "delivery")
        elif group == "VISION":
            directory = self.path.with_suffix(".rgb")/f"{turn:02d}"
            order = _vision(cycle, groups.pop("CLEAR"), rows, self.report["station"]["camera_path"],
                            directory, self.strips)
            slot = batch.slot_for(order, part, self.state.occupied)
            _match(slot, cycle["slot"], "available rack")
            self.events.append(dict(part_id=part, attempt=cycle["attempt"], verdict=order["verdict"],
                                    slot=slot, score=order["score"], gap_deg=cycle["scan"]["gap_deg"]))
        elif group == "SORT":
            slot = cycle["slot"]
            audit = FeedingAudit(DT, sort_transfer.SEAT, motion.RACKS[slot], sort_transfer.TRAVEL_Z, BASE, slot)
            _match(line._transfer(rows, audit), cycle["sorting"], "sorting")
            last = rows[-1]
            batch.check_parked(last["center_m"], last["axis"], last["pads_n"], last["rack_n"][slot],
                               self.state.outputs[slot]["center_stage_m"])
            self.state.occupied[slot] = part
        elif group == "RELOAD":
            audit = motion.ReturnAudit(DT, BASE, mobile)
            _match(line._transfer(rows, audit), cycle["rework_pickup"], "rework pickup")
            if self.state.occupied.pop("REWELD") != part:
                raise ValueError("rework pickup changed pipe identity")
        elif group == "BACK":
            _match(max(map(batch.back_loaded, rows)), cycle["max_rework_drift_m"], "return drift")
        else:
            raise ValueError(f"unsupported parallel operation {group}")


class _Overlap:
    """Measure the requested simultaneous work from the same physical ticks."""
    def __init__(self, report):
        self.windows = report["summary"]["triple_windows"]
        self.straight = report["summary"]["triple_translation_windows"]
        self.trace = next(s["begin"] for s in report["sequence"] if s["cycle"] == 2 and s["group"] == "TRACE")
        self.weld = report["cycles"][1]["weld_samples"]
        start = next(s["begin"] for s in report["sequence"] if s["cycle"] == 1 and s["group"] == "VISION")
        self.exposures = {start+k: i for i, k in enumerate(report["cycles"][0]["scan"]["sample_ticks"][:-1])}
        if "capture" in report or report.get("synchronized_views"):
            expected = [(tick, index) for tick, index in self.exposures.items()
                        if any(w["begin"] < tick <= w["end"] for w in self.windows)]
            _match(expected, [(v["step"], v["sector"]) for v in report["synchronized_views"]],
                   "synchronized camera views")
        self.steps = self.images = self.straight_images = 0
        self.separation = self.chassis = self.load = 0.

    def update(self, step, world, rows):
        if not any(w["begin"] < step <= w["end"] for w in self.windows):
            return
        if ([rows[part]["phase"] for part in PARTS] != ["RGB_SCAN", "WELD", "SUPPLY_TRANSPORT"]
                or self.weld[step-self.trace-1]["arc"] is not True):
            raise ValueError("missing simultaneous scan, arc or loaded drive")
        self.steps += 1
        self.images += step in self.exposures
        chassis = world["carriers"][1][:3]
        pipe = world["tubes"][PARTS[2]]["center_m"]
        self.separation = max(self.separation, math.dist(chassis, pipe))
        for w in self.straight:
            if step == w["begin"]:
                self.start = chassis, pipe
            if w["begin"] < step <= w["end"]:
                self.straight_images += step in self.exposures
            if step == w["end"]:
                self.chassis += math.dist(chassis[:2], self.start[0][:2])
                self.load += math.dist(pipe[:2], self.start[1][:2])

    def result(self):
        if not (self.steps and self.straight_images and self.separation <= .005
                and self.chassis > .01 and self.load > .01):
            raise ValueError("no concurrent scan during measured loaded travel")
        return dict(arc_steps=self.steps, overlap_s=self.steps*DT, camera_sectors=self.images,
                    translating_camera_sectors=self.straight_images,
                    straight_carrier_b_displacement_m=self.chassis,
                    straight_pipe_03_displacement_m=self.load, max_pipe_to_cradle_error_m=self.separation)


def replay(path, *, strips=False):
    path = Path(path)
    with path.open(encoding="utf8") as stream:
        report = json.load(stream)
    if report["status"] != "PASSED_SIMULATED_PARALLEL_LINE" or report["errors"] != []:
        raise ValueError("parallel run did not complete")
    fleet, route = Fleet(report["survey"]), InspectionRoute()
    plan = _schedule(report, fleet, route)
    mobile = seated_center(report["deck"]["height_m"])
    _layout(report, fleet, route, mobile)
    state = _World(report["outputs"], mobile, fleet, route)
    passes, overlap = _Passes(report, state, path, strips), _Overlap(report)
    for step, world, segments, rows in _frames(path, plan):
        state.update(step, world, segments, rows)
        for s in segments:
            if not schedule.vacant(s):
                passes.update(step, s, rows[s["part_id"]])
        overlap.update(step, world, rows)
    _match(state.occupied, report["occupancy"], "terminal occupancy")
    _match(fleet.summary(), report["fleet"], "measured AMR clearances")
    return dict(**report["summary"], measured_overlap=overlap.result(), events=passes.events,
                occupancy=state.occupied, fleet=fleet.summary(), sensor_input="strips" if strips else "full RGB",
                verified_sectors=sum(len(c["scan"]["observations"]) for c in report["cycles"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--strips", action="store_true", help="use camera crops plus full closure exposures")
    args = parser.parse_args()
    print(json.dumps(replay(args.report, strips=args.strips), indent=2, allow_nan=False))
