"""Contact evidence for the welded tube travelling via the AMR to inspection.

Each sample describes the same free roll-formed tube. All coordinates share a world
frame. The two fixed-attitude carries have independent measured TCP offsets.
The pipe axis is unoriented and cannot reveal spin about its own axis.
"""
import math

import numpy as np

from fdw_sim.visualization.pipe_fixture import PIPE_LENGTH_M
from fdw_sim.visualization.pipe_lift import TCP_Z_M
from fdw_sim.visualization.pipe_transfer_evidence import verify_setdown


PHASES = ("PICK_APPROACH", "PICK_CLOSE", "PICK_LIFT", "TO_AMR", "AMR_LOWER",
          "AMR_OPEN", "AMR_CLEAR", "TRANSPORT", "UNLOAD_APPROACH", "UNLOAD_CLOSE",
          "UNLOAD_LIFT", "TO_INSPECTION", "INSPECT_LOWER", "INSPECT_OPEN", "INSPECT_CLEAR")

_SUPPORTS = ("source_n", "cradle_n", "target_n")
# Each fixture reports front left/right, then rear left/right rail forces.
_FIELDS = [("time_s", float), ("center_m", float, 3), ("axis", float, 3),
           ("tcp_m", float, 3), ("cradle_m", float, 3), ("yaw_rad", float),
           ("pads_n", float, 2), ("other_n", float)] + [(k, float, 4) for k in _SUPPORTS]
_DTYPE = np.dtype(_FIELDS)


def _snapshot(row):
    # Explicit shapes prevent a single force being broadcast to both fingers.
    record = np.empty((), _DTYPE)
    for key in _DTYPE.names:
        v = np.asarray(row[key])
        if v.shape != _DTYPE[key].shape or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
            raise ValueError(f"invalid {key}")
        if key.endswith("_n") and (v < 0.).any():
            raise ValueError(f"negative {key}")
        record[key] = v
    if abs(np.linalg.norm(record["axis"])-1.) > .001:
        raise ValueError("expected unit pipe axis")
    return record[()]


class InspectionEvidence:
    """Snapshot every physics tick. Both live gates and the final audit use the same checks."""

    def __init__(self, dt, source, target, mass_kg):
        if not math.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("invalid transferred mass")
        self.mass = mass_kg
        self.min_pad = .1 * mass_kg * 9.81
        self.min_rest = .8 * mass_kg * 9.81
        self.dt = float(dt)
        ends = np.array([source, target], float)
        if (not 0. < self.dt <= .05 or ends.shape != (2, 3) or not np.isfinite(ends).all()
                or math.dist(*ends[:, :2]) < .05):
            raise ValueError("expected dt <= 50 ms and distinct finite bench seat coordinates")
        self.source, self.target = ends
        self.window = math.ceil(.1 / self.dt - 1e-9)
        self.data = {}
        self.errors = []
        self.last_time = None

    def update(self, row):
        if self.errors:
            return
        try:
            phase = row["phase"]
            if not self.data or phase != next(reversed(self.data)):
                if len(self.data) >= len(PHASES) or phase != PHASES[len(self.data)]:
                    raise ValueError(f"unexpected phase {phase!r} after {list(self.data)}")
                self.data[phase] = []
            sample = _snapshot(row)
            time = float(sample["time_s"])
            if time < 0 or (self.last_time is not None and abs(time-self.last_time-self.dt) > 1e-6):
                raise ValueError(f"{phase}: nonuniform or missing physics step at {time}")
            self.last_time = time
            self.data[phase].append(sample)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self.errors.append(f"invalid inspection feedback: {exc}")

    def _require(self, action, phases):
        if not self.data or next(reversed(self.data)) not in phases:
            raise ValueError(f"{action} blocked: expected {phases}")
        errors = self._audit()["errors"]
        if errors:
            raise ValueError(f"{action} blocked: " + " | ".join(errors))

    def require_pick(self):
        """Before either lift, verify the pipe and both fingers at closure."""
        self._require("pick", ("PICK_CLOSE", "UNLOAD_CLOSE"))

    def require_release(self):
        """Before either open command, verify bilateral restraint and both V saddles."""
        self._require("release", ("AMR_LOWER", "INSPECT_LOWER"))

    def require_departure(self):
        """Check support, clear pads and vertical wrist clearance before driving."""
        self._require("transport", ("AMR_CLEAR",))

    def _min_mean(self, values):
        return float(np.convolve(values, np.ones(self.window)/self.window, mode="valid").min())

    def result(self):
        report = self._audit()
        if tuple(self.data) != PHASES:
            report["errors"].append(f"incomplete sequence, missing {PHASES[len(self.data):]}")
        if not report["errors"]:
            report["status"] = "PASSED_SIMULATED_INSPECTION_TRANSFER"
        return report

    def _audit(self):
        errors = list(self.errors)
        report = dict(status="FAILED", errors=errors, phases=[], passed_phases=0, dt_sec=self.dt,
                      mass_kg=self.mass, source_m=self.source.tolist(), target_m=self.target.tolist(),
                      force_window_sec=self.window*self.dt, minimum_bilateral_force_n=self.min_pad,
                      minimum_rest_force_n=self.min_rest, max_slip_m=0.)
        for phase, rows in self.data.items():
            if len(rows) < self.window:
                errors.append(f"{phase}: insufficient samples ({len(rows)})")
        if errors:
            return report

        data = {k: np.asarray(v, dtype=_DTYPE) for k, v in self.data.items()}
        previous = None
        for phase, samples in data.items():
            row = dict(phase=phase, steps=len(samples), elapsed_sec=len(samples)*self.dt)
            report["phases"].append(row)
            before = len(errors)

            def check(key, value, limit, minimum=False):
                row[key] = float(value)
                if not (value >= limit if minimum else value <= limit):
                    errors.append(f"{phase}: {key}={value:.6g} {'<' if minimum else '>'} {limit:.6g}")

            pos, axis, tcp = samples["center_m"], samples["axis"], samples["tcp_m"]
            pads, cradle, yaw = samples["pads_n"], samples["cradle_m"], samples["yaw_rad"]
            last = samples[0] if previous is None else previous[-1]
            transport = phase == "TRANSPORT"
            unloading = phase.startswith(("UNLOAD_", "INSPECT_")) or phase == "TO_INSPECTION"
            carry = phase in ("TO_AMR", "TO_INSPECTION")
            approach, close, lift, lower, opening, clear = (
                phase.endswith("_"+suffix) for suffix in ("APPROACH", "CLOSE", "LIFT", "LOWER", "OPEN", "CLEAR"))
            if transport:
                seat, support = cradle, "cradle_n"
            elif approach or close or lift:
                seat, support = (cradle, "cradle_n") if unloading else (self.source, "source_n")
            else:
                seat, support = (self.target, "target_n") if unloading else (cradle, "cradle_n")
            rails = samples[support]
            delta = pos-seat
            dist = np.linalg.norm(delta, axis=1)
            steps = np.diff(np.vstack((last["center_m"], pos)), axis=0)
            row.update(last_center_m=pos[-1].tolist(), mean_pad_n=pads.mean(axis=0).tolist(),
                       mean_support_n=float(rails.sum(axis=1).mean()))
            check("peak_center_speed_m_s", np.linalg.norm(steps, axis=1).max()/self.dt,
                  1.55 if transport else 1.)
            check("peak_other_n", samples["other_n"].max(), .01)
            foreign = sum(samples[k].sum(axis=1) for k in _SUPPORTS if carry or k != support)
            check("peak_unexpected_support_n", foreign.max(), .01)

            # The pipe remains parallel to the cradle's local Y. At each bench
            # the cradle must be parked at its respective docking heading.
            along = -axis[:, 0]*np.sin(yaw) + axis[:, 1]*np.cos(yaw)
            across = axis[:, 0]*np.cos(yaw) + axis[:, 1]*np.sin(yaw)
            angle = np.degrees(np.arctan2(np.hypot(across, axis[:, 2]), np.abs(along)))
            check("max_axis_error_deg", angle.max(), 2.-1e-10)
            if not transport:
                heading = math.pi/2 if unloading else 0.
                err = yaw-heading
                check("max_dock_yaw_error_deg", np.degrees(abs(np.arctan2(np.sin(err), np.cos(err)))).max(), .1)
                dock = data["TRANSPORT"][-1] if unloading else data["PICK_APPROACH"][0]
                check("max_dock_drift_m", np.linalg.norm(cradle-dock["cradle_m"], axis=1).max(), .001)
            if approach or close or opening or clear:
                check("max_seat_error_m", dist.max(), .003)
            if approach or clear or transport or opening:
                # At release the jaws can temporarily carry part of the weight.
                # Check full support as soon as both jaws are clear.
                # Include the preceding free tail across the arm-to-AMR
                # transitions so a loss straddling two phases cannot hide.
                joined = (np.concatenate((previous[-self.window:], samples))
                          if previous is not None else samples)
                free = joined[-self.window:] if opening else joined
                check("peak_released_pad_n", free["pads_n"].max(), .01)
                check("min_support_n", self._min_mean(free[support].sum(axis=1)), self.min_rest, True)
                stations = joined[support].reshape(-1, 2, 2).sum(axis=2)
                check("min_front_n", self._min_mean(stations[:, 0]), .01, True)
                check("min_rear_n", self._min_mean(stations[:, 1]), .01, True)
            if approach:
                check("tcp_descent_m", tcp[0, 2]-tcp[-1, 2], .090, True)
            if close:
                tail = samples[-self.window:]
                check("min_closed_pad_n", tail["pads_n"].min(), self.min_pad, True)
                check("max_grasp_offset_error_m", np.linalg.norm(
                    tail["tcp_m"]-tail["center_m"]-[0, 0, TCP_Z_M], axis=1).max(), .005)
            if lift or carry or lower:
                closed = data["UNLOAD_CLOSE" if unloading else "PICK_CLOSE"][-self.window:]
                offset = (closed["center_m"]-closed["tcp_m"]).mean(axis=0)
                check("max_slip_m", np.linalg.norm(pos-tcp-offset, axis=1).max(), .003)
                report["max_slip_m"] = max(report["max_slip_m"], row["max_slip_m"])
                # Take the weaker pad *before* averaging. Include the boundary
                # to catch losses split across adjacent phases.
                motion = np.vstack((previous["pads_n"][-self.window:], pads))
                check("min_bilateral_n", self._min_mean(motion.min(axis=1)), self.min_pad, True)
            if lift or lower:
                check("max_xy_error_m", np.linalg.norm(delta[:, :2], axis=1).max(), .005)
                above = delta[:, 2] - PIPE_LENGTH_M/2 * abs(axis[:, 2]) > .005
                if above.any():
                    check("peak_airborne_support_n", rails[above].sum(axis=1).max(), .01)
                check("min_height_over_seat_m", delta[:, 2].min(), -.003, True)
                if lift:
                    check("lift_m", pos[-1, 2]-last["center_m"][2], .095, True)
                if lower:
                    w = self.window
                    try:
                        verify_setdown(delta[-w:], np.zeros(3), pads[-w:], rails[-w:], self.min_pad)
                    except ValueError as exc:
                        errors.append(f"{phase}: {exc}")
                    row.update(setdown_error_m=float(dist[-1]), min_seated_pad_n=float(pads[-w:].min()),
                               min_saddle_n=float(rails[-w:].reshape(-1, 2, 2).sum(axis=2).min()))
            if carry:
                check("carry_m", math.dist(pos[-1, :2], last["center_m"][:2]), .050, True)
                # Each leg changes height near the AMR, whose cradle is the
                # lower of the two seats. A sagging tube must still clear it.
                check("min_cradle_clearance_m", (pos[:, 2]-cradle[:, 2]).min(), .090, True)
                check("end_xy_error_m", np.linalg.norm(delta[-1, :2]), .005)
                check("end_clearance_m", delta[-1, 2], .090, True)
                row["horizontal_path_m"] = float(np.linalg.norm(steps[:, :2], axis=1).sum())
            if clear:
                check("tcp_raise_m", tcp[-1, 2]-last["tcp_m"][2], .090, True)
                check("settled_excursion_m", np.linalg.norm(pos[-self.window:]-pos[-1], axis=1).max(), .001)
                if unloading:
                    report.update(final_center_m=pos[-1].tolist(), final_position_error_m=float(dist[-1]))
            if transport:
                check("max_transport_error_m", dist.max(), .005)
                check("transport_displacement_m", math.dist(last["center_m"][:2], pos[-1, :2]), 1., True)
                speed = np.diff(np.vstack((last["cradle_m"], cradle)), axis=0)/self.dt
                check("peak_cradle_speed_m_s", np.linalg.norm(speed, axis=1).max(), 1.55)
                turn = np.diff(np.unwrap(np.r_[last["yaw_rad"], yaw]))
                check("peak_yaw_rate_rad_s", abs(turn).max()/self.dt, 1.5)
                report.update(transport_path_m=float(np.linalg.norm(steps[:, :2], axis=1).sum()),
                              max_transport_error_m=row["max_transport_error_m"])
            previous = samples
            row["status"] = "PASSED" if before == len(errors) else "FAILED"
            report["passed_phases"] += int(row["status"] == "PASSED")
        return report
