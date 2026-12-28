"""Evaluate measured motion and contact forces of a vertical pipe lift.

The pipe axis is unoriented. Rotation about the pipe axis cannot be inferred
from this signal. TCP-relative translation assumes a fixed gripper attitude.
"""
import math

import numpy as np


PHASES = ("SETTLE_ON_SUPPORT", "CLOSE_CONTACT", "LIFT", "HOLD_UNSUPPORTED",
          "LOWER", "OPEN_RELEASE", "REST_ON_SUPPORT")


class PipeLiftEvidence:
    """Collect one observation after each physics step, never a commanded pose."""

    def __init__(self, dt, mass_kg, radius_m, length_m, planned_lift_m):
        values = (dt, mass_kg, radius_m, length_m, planned_lift_m)
        if not all(math.isfinite(v) and v > 0 for v in values) or dt > .05 or planned_lift_m < .01:
            raise ValueError("expected positive pipe data, dt <= 50 ms and a lift of at least 10 mm")
        self.dt, self.mass, self.radius, self.length, self.lift = map(float, values)
        self.window = math.ceil(.1 / self.dt - 1e-9)
        self.data = {}
        self.errors = []

    def update(self, phase, position_m, axis_world, tcp_world_m, left_n, right_n, support_n, other_n):
        if self.errors:
            return
        if phase != next(reversed(self.data), None) or not self.data:
            if len(self.data) == len(PHASES) or phase != PHASES[len(self.data)]:
                self.errors.append(f"unexpected phase {phase!r} after {list(self.data)}")
                return
            self.data[phase] = []
        try:
            xyz = np.asarray([position_m, axis_world, tcp_world_m], dtype=float)
            forces = np.asarray([left_n, right_n, support_n, other_n], dtype=float)
            if (xyz.shape != (3, 3) or not np.isfinite(xyz).all()
                    or abs(np.linalg.norm(xyz[1]) - 1.) > .001
                    or forces.shape != (4,) or not np.isfinite(forces).all() or np.any(forces < 0)):
                raise ValueError("expected finite xyz, unit pipe axis and nonnegative forces")
            self.data[phase].append(np.r_[xyz.ravel(), forces])
        except (TypeError, ValueError, OverflowError) as exc:
            self.errors.append(f"{phase} step {len(self.data[phase])}: {exc}")

    def _min_mean(self, values):
        # The weakest sliding window includes windows that cross a phase boundary
        # when the caller joins consecutive motion phases.
        return float(np.min(np.convolve(values, np.ones(self.window)/self.window, mode="valid")))

    def result(self):
        minimum_pad = max(.01, .1 * self.mass * 9.81)
        minimum_support = .8 * self.mass * 9.81
        errors = list(self.errors)
        report = dict(status="FAILED", errors=errors, phases=[], dt_sec=self.dt,
                      mass_kg=self.mass, radius_m=self.radius, length_m=self.length,
                      planned_lift_m=self.lift, force_window_sec=self.window*self.dt,
                      minimum_bilateral_force_n=minimum_pad, minimum_rest_force_n=minimum_support,
                      scope="vertical simulated lift only; no axial spin, payload rating or real hardware check")
        for phase in PHASES:
            n = len(self.data.get(phase, []))
            if n * self.dt + 1e-9 < (3. if phase == "HOLD_UNSUPPORTED" else .5):
                errors.append(f"{phase}: insufficient samples ({n} steps)")
        if errors:
            return report

        data = {name: np.asarray(samples) for name, samples in self.data.items()}
        tail = math.ceil(.5/self.dt - 1e-9)
        start = data["SETTLE_ON_SUPPORT"][-tail:, :3].mean(axis=0)
        closed = data["CLOSE_CONTACT"][-self.window:]
        grasp_offset = (closed[:, :3] - closed[:, 6:9]).mean(axis=0)
        report["initial_center_m"] = start.tolist()
        report["closed_offset_from_tcp_m"] = grasp_offset.tolist()
        max_error = min(.005, .1*self.lift)
        motion = np.concatenate([data["CLOSE_CONTACT"][-self.window:], data["LIFT"],
                                 data["HOLD_UNSUPPORTED"], data["LOWER"]])
        # Taking the minimum before averaging rejects alternating one-sided impacts.
        bilateral = self._min_mean(np.minimum(motion[:, 9], motion[:, 10]))
        report["minimum_motion_bilateral_n"] = bilateral
        if bilateral < minimum_pad:
            errors.append(f"bilateral grasp lost across lift/hold/lower: {bilateral:.4f} N")

        previous = start
        for phase, samples in data.items():
            row = dict(phase=phase, steps=len(samples), elapsed_sec=len(samples)*self.dt)
            report["phases"].append(row)
            phase_errors = []

            def check(key, value, limit, minimum=False):
                row[key] = float(value)
                if (value < limit if minimum else value > limit):
                    phase_errors.append(f"{phase}: {key}={value:.6g} {'<' if minimum else '>'} {limit:.6g}")

            pos, axis, tcp = samples[:, :3], samples[:, 3:6], samples[:, 6:9]
            forces = samples[:, 9:]
            dz = pos[:, 2] - start[2]
            tilt = np.arctan2(np.hypot(axis[:, 0], axis[:, 2]), np.abs(axis[:, 1]))
            check("max_axis_error_deg", np.degrees(tilt).max(), 5.)
            check("peak_other_n", forces[:, 3].max(), .01)
            trajectory = pos if phase == "SETTLE_ON_SUPPORT" else np.vstack([previous, pos])
            check("peak_center_speed_m_s", np.linalg.norm(np.diff(trajectory, axis=0), axis=1).max()/self.dt, 1.)
            previous = pos[-1]
            row.update(last_center_m=pos[-1].tolist(), last_lift_m=float(dz[-1]),
                       mean_left_n=float(forces[:, 0].mean()), mean_right_n=float(forces[:, 1].mean()),
                       mean_support_n=float(forces[:, 2].mean()))
            if phase in ("SETTLE_ON_SUPPORT", "REST_ON_SUPPORT"):
                check("min_support_n", self._min_mean(forces[-tail:, 2]), minimum_support, True)
                check("max_settled_excursion_m", np.linalg.norm(pos[-tail:] - pos[-1], axis=1).max(), .001)
                check("settled_position_error_m", np.linalg.norm(pos[-1]-start), .003)
                check("peak_pad_n", forces[-tail:, :2].max(), .01)
            if phase == "CLOSE_CONTACT":
                check("min_closed_bilateral_n", self._min_mean(forces[-2*self.window:, :2].min(axis=1)),
                      minimum_pad, True)
                check("prelift_displacement_m", np.linalg.norm(pos[-1]-start), .003)
            if phase in ("LIFT", "HOLD_UNSUPPORTED", "LOWER"):
                check("max_slip_m", np.linalg.norm(pos - tcp - grasp_offset, axis=1).max(), .003)
                check("max_horizontal_motion_m", np.linalg.norm(pos[:, :2] - start[:2], axis=1).max(), .005)
                check("min_bilateral_n", self._min_mean(forces[:, :2].min(axis=1)), minimum_pad, True)
                check("max_lift_m", dz.max(), self.lift+max_error)
                check("min_lift_m", dz.min(), -.003, True)
                airborne = dz - self.length/2*np.sin(tilt) > .005
                if np.any(airborne):
                    check("peak_airborne_support_n", forces[airborne, 2].max(), .01)
            if phase == "LIFT":
                check("final_lift_m", dz[-1], self.lift-max_error, True)
                report["measured_lift_m"] = float(dz[-1])
            if phase == "HOLD_UNSUPPORTED":
                check("min_hold_lift_m", dz.min(), self.lift-max_error, True)
                check("peak_support_n", forces[:, 2].max(), .01)
                check("max_hold_excursion_m", np.linalg.norm(pos - pos[0], axis=1).max(), .002)
                # Conservative vertical rise of the lowest pipe envelope. This
                # is relative to initial bottom height, not a V-face distance.
                check("min_bottom_rise_m", (dz - self.length/2*np.sin(tilt)).min(), .005, True)
                report["hold_sec"] = len(samples)*self.dt
                report["min_hold_lift_m"] = row["min_hold_lift_m"]
            if phase == "LOWER":
                check("setdown_error_m", np.linalg.norm(pos[-1] - start), .003)
            if phase == "OPEN_RELEASE":
                check("released_peak_pad_n", forces[-self.window:, :2].max(), .01)
            if phase in ("OPEN_RELEASE", "REST_ON_SUPPORT"):
                check("max_release_displacement_m", np.linalg.norm(pos - start, axis=1).max(), .005)
            row["status"] = "FAILED" if phase_errors else "PASSED"
            errors.extend(phase_errors)
        report["passed_phases"] = sum(p["status"] == "PASSED" for p in report["phases"])
        if not errors:
            report["status"] = "PASSED_SIMULATED_PIPE_LIFT"
        return report
