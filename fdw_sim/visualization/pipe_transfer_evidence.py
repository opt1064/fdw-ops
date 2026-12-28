"""Judge a gravity-loaded transfer from measured pipe, pad and saddle feedback.

All positions share the arm-base frame. The pipe axis is unoriented, nominally
parallel to Y. Translational slip assumes the TCP attitude stays fixed. This
signal does not observe rotation about the pipe's own axis.
"""
import math

import numpy as np


PHASES = ("APPROACH_OPEN", "SETTLE_ON_SUPPORT", "CLOSE_CONTACT", "LIFT",
          "CLEAR_BENCH", "CARRY", "HOLD_ABOVE_JIG", "LOWER", "OPEN_RELEASE",
          "REST_ON_JIG", "RETRACT_OPEN")
_LOADED = ("LIFT", "CLEAR_BENCH", "CARRY", "HOLD_ABOVE_JIG", "LOWER")
_AIRBORNE = ("CLEAR_BENCH", "CARRY", "HOLD_ABOVE_JIG")


def verify_setdown(pos, target, pads, rails, min_pad):
    """Require continuous bilateral restraint and both V stations before opening."""
    pos, pads, rails = (np.asarray(v, float) for v in (pos, pads, rails))
    n = len(pos)
    if (not n or pos.shape != (n, 3) or pads.shape != (n, 2) or rails.shape != (n, 4)
            or not np.all(np.linalg.norm(pos-target, axis=1) <= .003)
            or not np.all(pads >= min_pad)
            or not np.all(rails.reshape(n, 2, 2).sum(axis=2) >= .01)):
        raise ValueError("release blocked: both pads and both jig saddles must support the seated pipe")


class PipeTransferEvidence:
    """Collect one independent snapshot per physics step, including phase boundaries."""

    def __init__(self, dt, mass_kg, radius_m, length_m, source, target, travel_z):
        self.dt, self.mass, self.radius, self.length, self.travel_z = map(
            float, (dt, mass_kg, radius_m, length_m, travel_z))
        ends = np.array([source, target], dtype=float)
        if (not all(math.isfinite(v) and v > 0 for v in (self.dt, self.mass, self.radius, self.length))
                or self.dt > .05 or ends.shape != (2, 3) or not np.isfinite(ends).all()
                or not math.isfinite(self.travel_z) or self.travel_z < ends[0, 2] + .100
                or self.travel_z < ends[1, 2] + .010 or math.dist(*ends[:, :2]) < .050):
            raise ValueError("expected a positive pipe, dt <= 50 ms, distinct seats and overhead travel")
        self.source, self.target = ends
        self.window = math.ceil(.1/self.dt - 1e-9)
        self.data = {}
        self.errors = []

    def update(self, phase, pos, axis, tcp, left_n, right_n, source_forces, target_forces, other_n):
        """Rails are ordered front left/right then rear left/right for each fixture."""
        if self.errors:
            return
        if not self.data or phase != next(reversed(self.data)):
            if len(self.data) == len(PHASES) or phase != PHASES[len(self.data)]:
                self.errors.append(f"unexpected phase {phase!r} after {list(self.data)}")
                return
            self.data[phase] = []
        try:
            vectors = np.asarray([pos, axis, tcp], dtype=float)
            rails = np.asarray([source_forces, target_forces], dtype=float)
            forces = np.asarray([left_n, right_n, other_n], dtype=float)
            if (vectors.shape != (3, 3) or not np.isfinite(vectors).all()
                    or abs(np.linalg.norm(vectors[1]) - 1.) > .001
                    or rails.shape != (2, 4) or forces.shape != (3,)
                    or not np.isfinite(rails).all() or np.any(rails < 0)
                    or not np.isfinite(forces).all() or np.any(forces < 0)):
                raise ValueError("expected finite poses, unit axis and nonnegative pad and rail forces")
            self.data[phase].append(np.concatenate((vectors.ravel(), forces, rails.ravel())))
        except (ValueError, TypeError, OverflowError) as exc:
            self.errors.append(f"{phase} step {len(self.data[phase])}: {exc}")

    def _min_mean(self, values):
        return float(np.convolve(values, np.ones(self.window)/self.window, mode="valid").min())

    def require_setdown(self):
        rows = np.asarray(self.data.get("LOWER", [])[-self.window:])
        if len(rows) != self.window or self.errors:
            raise ValueError("release blocked: missing lowering feedback")
        verify_setdown(rows[:, :3], self.target, rows[:, 9:11], rows[:, 16:20],
                       max(.01, .1*self.mass*9.81))

    def result(self):
        errors = list(self.errors)
        minimum_pad = max(.01, .1*self.mass*9.81)
        minimum_support = .8*self.mass*9.81
        distance = math.dist(self.source[:2], self.target[:2])
        report = dict(status="FAILED", errors=errors, phases=[], dt_sec=self.dt,
                      mass_kg=self.mass, radius_m=self.radius, length_m=self.length,
                      source_m=self.source.tolist(), target_m=self.target.tolist(),
                      travel_z_m=self.travel_z, planned_transfer_m=distance,
                      force_window_sec=self.dt*self.window, minimum_bilateral_force_n=minimum_pad,
                      minimum_rest_force_n=minimum_support,
                      scope="stationary simulated transfer only, no axial spin or real payload validation")
        tail = math.ceil(.5/self.dt - 1e-9)
        for phase in PHASES:
            n = len(self.data.get(phase, []))
            if n < tail:
                errors.append(f"{phase}: insufficient samples ({n} steps)")
        if errors:
            return report

        data = {k: np.asarray(rows) for k, rows in self.data.items()}
        start = data["SETTLE_ON_SUPPORT"][-tail:, :3].mean(axis=0)
        closed = data["CLOSE_CONTACT"][-self.window:]
        offset = (closed[:, :3] - closed[:, 6:9]).mean(axis=0)
        # Check overlapping windows across phase boundaries too. Taking the
        # minimum first rejects alternating one-sided contacts.
        motion = np.concatenate([closed, *(data[name] for name in _LOADED)])
        bilateral = self._min_mean(motion[:, 9:11].min(axis=1))
        if bilateral < minimum_pad:
            errors.append(f"lost bilateral contact across motion: {bilateral:.6g} N")
        report.update(initial_center_m=start.tolist(), closed_offset_from_tcp_m=offset.tolist(),
                      minimum_motion_bilateral_n=bilateral, max_slip_m=0.)

        previous = data["APPROACH_OPEN"][0, :3]
        for phase, samples in data.items():
            row = dict(phase=phase, steps=len(samples), elapsed_sec=len(samples)*self.dt)
            report["phases"].append(row)
            phase_errors = []

            def check(key, value, limit, minimum=False):
                row[key] = float(value)
                if (value < limit if minimum else value > limit):
                    phase_errors.append(f"{phase}: {key}={value:.6g} {'<' if minimum else '>'} {limit:.6g}")

            pos, axis, tcp, pads = samples[:, :3], samples[:, 3:6], samples[:, 6:9], samples[:, 9:11]
            # Rail readings are summed normal magnitudes, not vertical net force.
            saddles = samples[:, 12:].reshape(-1, 2, 2, 2).sum(axis=3)
            src, jig = saddles.sum(axis=2).T
            z = pos[:, 2]
            tilt = np.arctan2(np.hypot(axis[:, 0], axis[:, 2]), np.abs(axis[:, 1]))
            angle = np.degrees(tilt)
            row.update(last_center_m=pos[-1].tolist(), mean_left_n=float(pads[:, 0].mean()),
                       mean_right_n=float(pads[:, 1].mean()), mean_source_n=float(src.mean()),
                       mean_target_n=float(jig.mean()))
            check("max_axis_error_deg", angle.max(), 5.)
            check("peak_other_n", samples[:, 11].max(), .01)
            steps = np.diff(np.vstack([previous, pos]), axis=0)
            check("peak_center_speed_m_s", np.linalg.norm(steps, axis=1).max()/self.dt, 1.)
            if phase in ("APPROACH_OPEN", "SETTLE_ON_SUPPORT", "CLOSE_CONTACT", "LIFT"):
                check("peak_target_n", jig.max(), .01)
            if phase in ("LOWER", "OPEN_RELEASE", "REST_ON_JIG", "RETRACT_OPEN"):
                check("peak_source_n", src.max(), .01)
            if phase in ("APPROACH_OPEN", "SETTLE_ON_SUPPORT", "CLOSE_CONTACT"):
                check("max_source_error_m", np.linalg.norm(pos-self.source, axis=1).max(), .003)
            if phase in ("APPROACH_OPEN", "SETTLE_ON_SUPPORT", "REST_ON_JIG", "RETRACT_OPEN"):
                check("peak_pad_n", pads.max(), .01)
            if phase == "APPROACH_OPEN":
                check("tcp_descent_m", tcp[0, 2]-tcp[-1, 2], .095, True)
            if phase in ("SETTLE_ON_SUPPORT", "REST_ON_JIG", "RETRACT_OPEN"):
                station = 0 if phase == "SETTLE_ON_SUPPORT" else 1
                # Require load at both longitudinal stations even if the total
                # happens to be adequate on a single saddle.
                support = saddles[-tail:, station] if station == 0 else saddles[:, station]
                check("min_support_n", self._min_mean(support.sum(axis=1)), minimum_support, True)
                check("min_front_n", self._min_mean(support[:, 0]), .01, True)
                check("min_rear_n", self._min_mean(support[:, 1]), .01, True)
                check("max_settled_excursion_m", np.linalg.norm(pos[-tail:]-pos[-1], axis=1).max(), .001)
                check("max_settled_axis_error_deg", angle[-tail:].max(), 1.)
            if phase == "CLOSE_CONTACT":
                check("min_closed_bilateral_n", self._min_mean(pads[-2*self.window:].min(axis=1)),
                      minimum_pad, True)
            if phase in _LOADED:
                check("max_slip_m", np.linalg.norm(pos-tcp-offset, axis=1).max(), .003)
                report["max_slip_m"] = max(report["max_slip_m"], row["max_slip_m"])
                check("min_bilateral_n", self._min_mean(pads.min(axis=1)), minimum_pad, True)
            if phase in ("LIFT", "LOWER"):
                seat = self.source if phase == "LIFT" else self.target
                check("max_xy_error_m", np.linalg.norm(pos[:, :2]-seat[:2], axis=1).max(), .005)
                check("min_height_over_seat_m", z.min()-seat[2], -.003, True)
                check("max_height_m", z.max(), self.travel_z+.005)
                above = z-seat[2] - self.length/2*np.abs(axis[:, 2]) > .005
                if above.any():
                    check("peak_airborne_support_n", (src+jig)[above].max(), .01)
            if phase == "LIFT":
                report["measured_lift_m"] = float(z[-1]-start[2])
                check("lift_error_m", abs(report["measured_lift_m"]-.100), .005)
            if phase in _AIRBORNE:
                check("peak_support_n", (src+jig).max(), .01)
                if phase == "CLEAR_BENCH":
                    check("end_height_error_m", abs(z[-1]-self.travel_z), .005)
                else:
                    check("peak_travel_height_error_m", np.abs(z-self.travel_z).max(), .005)
            if phase == "CLEAR_BENCH":
                check("max_height_m", z.max(), self.travel_z+.005)
                check("min_lift_m", z.min()-start[2], .095, True)
            if phase == "CARRY":
                check("carry_m", math.dist(previous[:2], pos[-1, :2]), min(.05, distance/2), True)
                check("end_xy_error_m", math.dist(pos[-1, :2], self.target[:2]), .005)
                report["measured_carry_m"] = row["carry_m"]
                # The curved path length differs from the end-to-end XY displacement.
                report["carry_horizontal_path_length_m"] = float(np.linalg.norm(steps[:, :2], axis=1).sum())
            if phase == "HOLD_ABOVE_JIG":
                check("max_xy_error_m", np.linalg.norm(pos[:, :2]-self.target[:2], axis=1).max(), .005)
                check("max_hold_excursion_m", np.linalg.norm(pos-pos[0], axis=1).max(), .002)
                report["hold_sec"] = row["elapsed_sec"]
            if phase == "LOWER":
                try:
                    self.require_setdown()
                except ValueError as exc:
                    phase_errors.append(str(exc))
                check("setdown_error_m", math.dist(pos[-1], self.target), .003)
                check("jig_before_open_n", jig[-self.window:].mean(), .01, True)
            if phase == "OPEN_RELEASE":
                check("released_peak_pad_n", pads[-self.window:].max(), .01)
            if phase in ("OPEN_RELEASE", "REST_ON_JIG", "RETRACT_OPEN"):
                check("max_jig_error_m", np.linalg.norm(pos-self.target, axis=1).max(), .005)
                check("settled_position_error_m", math.dist(pos[-1], self.target), .003)
            if phase == "RETRACT_OPEN":
                # TCP height increase is distinct from actual finger clearance,
                # which requires a separate measurement of the gripper shapes.
                tcp_raise = tcp[-1, 2] - data["REST_ON_JIG"][-1, 8]
                check("tcp_raise_m", tcp_raise, .095, True)
                report.update(final_center_m=pos[-1].tolist(), final_position_error_m=row["settled_position_error_m"],
                              measured_transfer_m=math.dist(pos[-1, :2], start[:2]))
            previous = pos[-1]
            errors.extend(phase_errors)
            row["status"] = "FAILED" if phase_errors else "PASSED"
        report["passed_phases"] = sum(p["status"] == "PASSED" for p in report["phases"])
        if not errors:
            report["status"] = "PASSED_SIMULATED_PIPE_TRANSFER"
        return report
