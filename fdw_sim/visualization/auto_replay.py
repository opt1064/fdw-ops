"""Kinematic illustration of a schedule using a previous parallel run.

The two arms sample their own active phase only. Recorded tube poses are
local to the welding base. During travel they follow the newly dispatched
carrier, whose route is in workshop coordinates. This is an animation, not
fresh contact, trajectory tracking, collision or RGB evidence.
"""
from bisect import bisect_right
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import auto_fleet, parallel_fleet, parallel_line
from .line_supply import SOURCE_XY
from .multi_supply import PITCH_M
from .parallel_metrics import HZ
from .pipe_fixture import PIPE_BASE_XYZ_M


_LOADED = {"SUPPLY_TRANSPORT", "TRANSPORT", "BACK_LOADED"}


def _track(path, phase):
    """Keep first, last and 10 Hz samples of one source motion."""
    length = phase["end"]-phase["begin"]
    samples, i = [], 0
    with gzip.open(path, "rb") as stream:
        for i, raw in enumerate(stream, 1):
            if i not in (1, length) and i % (HZ//10):
                continue
            row = json.loads(raw)
            if row["group"] != phase["group"] or row["phase"] != phase["phase"]:
                raise ValueError(f"incorrect source motion in {path.name}")
            x, y, _ = row["axis"]
            samples.append([i, *row["q_rad"], *row["receiver_rad"],
                            *row["center_m"], math.atan2(-x, y)])
    data = np.asarray(samples, float)
    if i != length or not samples or data.shape[1] != 17 or not np.isfinite(data).all():
        raise ValueError(f"missing or invalid data in {path.name}")
    data[:, -1] = np.unwrap(data[:, -1])
    return data


def _sample(data, u):
    tick = u*data[-1, 0]
    i = np.searchsorted(data[:, 0], tick)
    if i == 0:
        return data[0, 1:].copy()
    a, b = data[i-1], data[i]
    return a[1:] + (b[1:]-a[1:])*((tick-a[0])/(b[0]-a[0]))


def _at(rows, tick):
    """Last issued phase and its clamped progress, including idle holds."""
    i = bisect_right(rows, tick, key=lambda row: row["begin"])
    if not i:
        return None, 0.
    s = rows[i-1]
    return s, min(1., (tick-s["begin"])/(s["end"]-s["begin"]))


def _profile(s):
    return 4 if s["attempt"] == 2 else (int(s["part_id"].split("_")[-1])-1) % 3 + 1


class Replay:
    def __init__(self, report, source):
        source = Path(source)
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != report["source_sha256"]:
            raise ValueError("source report SHA-256 mismatch")
        self.source = json.loads(raw)
        if (report["status"] != "PASSED_SCHEDULED_LINE" or report["hz"] != HZ
                or self.source["status"] != "PASSED_SIMULATED_PARALLEL_LINE"
                or self.source["dt_sec"] != 1/HZ or self.source["errors"]):
            raise ValueError("expected complete scheduled and parallel runs at 120 Hz")
        sequence = sorted(report["sequence"], key=lambda s: s["begin"])
        self.steps = max(s["end"] for s in sequence)
        survey = self.source["survey"]
        routes, _ = auto_fleet._static(parallel_fleet.Fleet(survey), survey)
        self.drives = {"A": [], "B": []}
        self.arms = {"weld": [], "receiver": []}
        self.tubes = defaultdict(list)
        self.indices = []
        self.tracks = {}
        returning = set()
        for s in sequence:
            group, phase, part = s["group"], s["phase"], s["part_id"]
            if phase == "BACK_LOADED":
                phase = "ENTER_WELD" if part in returning else "RETURN_TO_BAY"
                returning.symmetric_difference_update([part])
            if phase in routes:
                legs = routes[phase]
                if sum(round(leg.duration*HZ) for leg in legs) != s["end"]-s["begin"]:
                    raise ValueError("carrier travel time mismatch")
                self.drives[s["carrier"]].append(dict(s, legs=legs))
            if group == "BACK" and s["phase"] != "BACK_LOADED":
                continue
            if group == "INDEX":
                self.indices.append(s)
            if group != "RESET":
                self.tubes[part].append(s)
            if s["phase"] in _LOADED:
                continue
            if parallel_line.receiver(group, phase):
                self.arms["receiver"].append(s)
            elif group not in ("INDEX", "SUPPLY"):
                self.arms["weld"].append(s)
        if returning:
            raise ValueError("unfinished loaded return")
        for i, s in enumerate(self.source["sequence"]):
            if s["group"] != "BACK" and s["phase"] not in _LOADED:
                key = (s["cycle"], s["group"], s["phase"])
                self.tracks[key] = _track(source.with_suffix(".ticks")/f"{i:04d}.jsonl.gz", s)
        self.start = self.tracks[1, "SUPPLY", "INFEED_SETTLE"][0, 1:]

    def _pose(self, s, u):
        cycle, group, phase = _profile(s), s["group"], s["phase"]
        if group == "INDEX":
            cycle = 2
        if group == "RESET":
            # The original last two racks had no recorded reset. When
            # deferring one repair, seek from the preceding sort rack.
            seek = phase == "SEEK_REWELD"
            template = 1 if seek else min(2, cycle)
            data = self.tracks[template, group, phase]
            row = _sample(data, u)
            if seek or (cycle in (3, 4) and phase == "EMPTY_TO_SEAT"):
                prior = _profile(_at(self.arms["receiver"], s["begin"]-1)[0])
                first = self.tracks[prior, "SORT", "RETRACT_OPEN"][-1, 7:13]
                last = data[-1, 7:13]
                row[6:12] = first+(last-first)*u*u*(3.-2.*u)
            return row
        return _sample(self.tracks[cycle, group, phase], u)

    def _carrier(self, name, tick):
        s, _ = _at(self.drives[name], tick)
        if s is None:
            return (*SOURCE_XY, 0.) if name == "A" else parallel_fleet.BERTH
        t = (tick-s["begin"])/HZ
        for leg in s["legs"]:
            if t <= leg.duration:
                return leg.sample(t)
            t -= leg.duration
        return s["legs"][-1].end

    def state(self, t_sec):
        """Seek to any simulation second. Angles are in radians about +Z."""
        if not math.isfinite(t_sec):
            raise ValueError("nonfinite replay time")
        tick = max(0, min(self.steps, round(t_sec*HZ, 8)))
        carriers = {name: self._carrier(name, tick) for name in self.drives}
        result = dict(carriers=carriers, tubes={})
        for arm, key, section in (("weld", "q", slice(0, 6)), ("receiver", "receiver_rad", slice(6, 12))):
            s, u = _at(self.arms[arm], tick)
            result[arm] = dict(s, u=u) if s and u < 1. else None
            result[key] = (self._pose(s, u) if s else self.start)[section].copy()
        # Illustrate the incoming queue at the measured pitch. Indexing
        # advances all waiting positions by the same measured shift.
        index, u = _at(self.indices, tick)
        shift = 0.
        if index:
            n = int(index["part_id"].split("_")[-1])
            shift = (n-1)*PITCH_M-(self._pose(index, u)[13]-self.start[13])
        for part, rows in self.tubes.items():
            s, u = _at(rows, tick)
            if not s:
                pose = self.start[12:].copy()
                pose[1] += (int(part.split("_")[-1])-1)*PITCH_M-shift
            elif s["phase"] in _LOADED:
                x, y, yaw = carriers[s["carrier"]]
                pose = np.array([x-PIPE_BASE_XYZ_M[0], y-PIPE_BASE_XYZ_M[1],
                                 self.source["mobile_seat_m"][2], yaw])
            else:
                pose = self._pose(s, u)[12:]
            result["tubes"][part] = pose
        return result
