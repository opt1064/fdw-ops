"""Validate a batch from the three live body poses and their own contact pairs."""
import math

import numpy as np

from ..cells.inspection.sort_release import RACK_BY_VERDICT
from .pipe_transfer_evidence import PipeTransferEvidence, PHASES
from .sort_transfer import DURATIONS, RACKS, RETURN_SEC, SOURCES, TRAVEL_Z


class SortEvidence:
    def __init__(self, orders, dt):
        if (len(orders) != 3 or len({o["part_id"] for o in orders}) != 3
                or {o["rack"] for o in orders} != set(RACKS)
                or any(o["rack"] != RACK_BY_VERDICT.get(o["verdict"]) for o in orders)
                or not math.isclose(dt, 1/120)):
            raise ValueError("invalid rack assignments or sampling rate")
        self.dt, self.orders = dt, orders
        self.audits = [PipeTransferEvidence(dt, .25, .0525, .525, SOURCES[i], RACKS[o["rack"]], TRAVEL_Z)
                       for i, o in enumerate(orders)]
        self.sequence = [(i, phase, round(seconds/dt)) for i in range(3)
                         for phase, seconds in ({**({"RETURN_OPEN": RETURN_SEC} if i else {}), **DURATIONS}).items()]
        self.count = self.steps = self.phase_index = 0
        self.parked_drift = [0.]*3
        self.receipts = []

    def update(self, row):
        if self.phase_index == len(self.sequence):
            raise ValueError("unexpected extra sample")
        i, phase, total = self.sequence[self.phase_index]
        if (np.shape(row["tcp_m"]) != (3,) or not np.isfinite(row["tcp_m"]).all()
                or row["phase"] != phase or row["index"] != i or len(row["pipes"]) != 3
                or abs(row["time_s"]-(self.steps+1)*self.dt) > 1e-6 or not math.isfinite(row["time_s"])):
            raise ValueError("incomplete or out-of-sequence sorting feedback")
        audit = self.audits[i]
        for k, p in enumerate(row["pipes"]):
            pos = np.asarray(p["center_m"])
            axis = np.asarray(p["axis"])
            if (axis.shape != (3,) or not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1.) > .001
                    or np.hypot(axis[0], axis[2]) > math.sin(math.radians(2.))):
                raise ValueError(f"invalid pipe axis for {k}")
            pads = p["pads_n"]
            src, dest = p["source_n"], p["target_n"]
            if (p["part_id"] != self.orders[k]["part_id"] or pos.shape != (3,)
                    or len(pads) != 2 or len(src) != 4 or len(dest) != 4
                    or not np.isfinite(pos).all()
                    or any(not 0 <= f <= 50 for f in [*pads, *src, *dest])
                    or not 0 <= p["other_n"] <= .01):
                raise ValueError("unexpected contact, invalid pipe identity or invalid measurement")
            if k == i and phase != "RETURN_OPEN":
                audit.update(phase, pos, p["axis"], row["tcp_m"], *pads, src, dest, p["other_n"])
                if audit.errors:
                    raise ValueError(audit.errors)
            else:
                placed = k < i
                goal = RACKS[self.orders[k]["rack"]] if placed else SOURCES[k]
                error = math.dist(pos, goal)
                self.parked_drift[k] = max(error, self.parked_drift[k])
                if error > .003 or max(*pads, sum(src if placed else dest)) > .01:
                    raise ValueError(f"disturbance of inactive tube {k} in {phase}: {p}")
                if self.steps >= 60:
                    a = dest if placed else src
                    if min(sum(a[:2]), sum(a[2:])) < .01:
                        raise ValueError(f"lost support on inactive tube {k}: {a}")
        self.count += 1
        self.steps += 1
        if self.count == total:
            if phase == "CLOSE_CONTACT":
                tail = np.array(audit.data[phase][-audit.window:])
                if tail[:, 9:11].min() < .1*.25*9.81:
                    raise ValueError("lift blocked without sustained bilateral contact")
            if phase == "LOWER":
                audit.require_setdown()
            if phase == PHASES[-1]:
                result = audit.result()
                if result["errors"] or result["passed_phases"] != len(PHASES):
                    raise ValueError(result["errors"])
                self.receipts.append(dict(**self.orders[i], **result))
            self.count = 0
            self.phase_index += 1

    def finish(self):
        if self.phase_index != len(self.sequence) or len(self.receipts) != 3:
            raise ValueError("incomplete sorting batch")
        return dict(transfers=self.receipts, parked_peak_error_m=self.parked_drift,
                    occupancy={o["rack"]: o["part_id"] for o in self.receipts},
                    verified_steps=self.steps, simulated_sort_verified=True)
