"""Assess fixture contact and tool retention from measured simulation feedback."""
from itertools import groupby
import math

import numpy as np


PHASES = ("CLAMP_CLOSE", "CLAMP_HOLD", "TO_GRIPPER_RACK", "DOCK_GRIPPER",
          "RELEASE_GRIPPER", "CLEAR_GRIPPER", "TO_TORCH", "DOCK_TORCH",
          "LOCK_TORCH", "LIFT_TORCH", "VERIFY_TORCH")
_LOCKS = ("gripper_flange", "gripper_rack", "torch_flange", "torch_rack")
_FRAMES = ("gripper_mount", "gripper_rack", "torch_mount", "torch_rack")


def _steps(duration, dt):
    if not math.isfinite(dt) or not 0 < dt <= .05:
        raise ValueError("invalid physics step")
    return math.ceil(duration / dt - 1e-9)


def _field(rows, name, width=None, *, signed=False):
    shape = (len(rows),) if width is None else (len(rows), width)
    a = np.asarray([row[name] for row in rows])
    if (a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all()
            or (not signed and (a < 0).any())):
        raise ValueError(f"invalid {name} measurements")
    return a.astype(float)


def _pipe(rows, target, dt, *, clamped):
    target = np.asarray(target, dtype=float)
    xyz = _field(rows, "center_m", 3, signed=True)
    axis = _field(rows, "axis", 3, signed=True)
    if (target.shape != (3,) or not np.isfinite(target).all() or
            np.max(abs(np.linalg.norm(axis, axis=1)-1.)) > .001):
        raise ValueError("invalid target or pipe axis")
    pads = _field(rows, "clamp_n", 4)
    rails = _field(rows, "jig_n", 4)
    other = _field(rows, "other_n")
    error = float(np.linalg.norm(xyz-target, axis=1).max())
    drift = float(np.linalg.norm(xyz-xyz[0], axis=1).max())
    tilt = float(np.degrees(np.arctan2(np.hypot(axis[:, 0], axis[:, 2]), abs(axis[:, 1]))).max())
    if error > .003 or tilt > 1. or (clamped and drift > .002):
        raise ValueError(f"pipe moved: seat error {error:.6g} m, drift {drift:.6g} m, tilt {tilt:.6g} deg")
    if other.max() > .01:
        raise ValueError("unexpected pipe contact")
    summary = dict(max_position_error_m=error, max_drift_m=drift, max_axis_error_deg=tilt,
                   peak_other_n=float(other.max()), final_center_m=xyz[-1].tolist())
    if clamped:
        # Include windows straddling transitions. Check the weakest concurrent
        # channel as well, so alternating unilateral impacts cannot pass.
        window = _steps(.1, dt)
        forces = np.column_stack([pads, rails.reshape(-1, 2, 2).sum(axis=2)])
        averages = np.lib.stride_tricks.sliding_window_view(forces, window, axis=0).mean(axis=-1)
        minima = averages.min(axis=0)
        weakest = [float(np.convolve(a.min(axis=1), np.ones(window)/window, "valid").min())
                   for a in (forces[:, :4], forces[:, 4:])]
        if weakest[0] < .15 - 1e-12 or weakest[1] < .01 - 1e-12:
            raise ValueError(f"lost clamp or jig contact: {weakest[0]:.5g}, {weakest[1]:.5g} N")
        summary.update(min_clamp_n=weakest[0], min_jig_n=weakest[1],
                       min_pad_forces_n=minima[:4].tolist(), min_saddle_forces_n=minima[4:].tolist(),
                       mean_pad_forces_n=pads.mean(axis=0).tolist(), hold_sec=len(rows)*dt)
    return summary


def require_clamp(rows, target, dt):
    """Block rack motion unless the last half-second supports a clamped pipe."""
    try:
        count = _steps(.5, dt)
        if len(rows) < count:
            raise ValueError("insufficient clamp hold feedback")
        return _pipe(rows[-count:], target, dt, clamped=True)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid clamp feedback: {exc}") from exc


def require_seats(row, *, both=False):
    """Check collar/seat contact reports, including clearance after extraction."""
    phase = row["phase"]
    gaps = row["seat_gaps_m"]
    index = PHASES.index(phase)
    for name, parked in (("Gripper", index >= PHASES.index("RELEASE_GRIPPER")),
                         ("Torch", index <= PHASES.index("LOCK_TORCH"))):
        for side in ("Front", "Rear"):
            key = name+"_"+side
            if both or parked:
                if not -.0005 <= gaps.get(key, math.inf) <= .0005:
                    raise ValueError(f"missing seated collar {key}")
            elif phase not in ("DOCK_GRIPPER", "LIFT_TORCH") and key in gaps:
                raise ValueError(f"unexpected seat contact {key}")


def _tools(rows, phase):
    index = PHASES.index(phase)
    grip = index < PHASES.index("RELEASE_GRIPPER")
    torch = index >= PHASES.index("LOCK_TORCH")
    expected = (grip, not grip, torch, not torch)
    for row in rows:
        require_seats(row)
        states = tuple(row["locks"][name] for name in _LOCKS)
        if any(type(s) not in (bool, np.bool_) for s in states) or states != expected:
            raise ValueError(f"unexpected lock feedback {states}")
    metrics = {}
    for key, active in zip(_FRAMES, expected):
        pos = _field(rows, key+"_error_m")
        ang = _field(rows, key+"_error_rad")
        # A lock change alone is inconclusive if the wrist and parked tool
        # never separate, or the new tool stays in its original nest.
        if key == "gripper_mount" and phase == "CLEAR_GRIPPER":
            metrics["gripper_separation_m"] = float(pos[-1])
            if pos[-1] < .025:
                raise ValueError("wrist has not cleared parked gripper")
        if key == "torch_rack" and phase == "VERIFY_TORCH":
            metrics["torch_separation_m"] = float(pos.min())
            if pos.min() < .095:
                raise ValueError("torch has not cleared rack")
        if active:
            pos_error, angle_error = pos.max(), ang.max()
        elif ((phase == "DOCK_GRIPPER" and key == "gripper_rack") or
              (phase == "DOCK_TORCH" and key == "torch_mount")):
            pos_error, angle_error = pos[-1], ang[-1]
        else:
            continue
        metrics[key+"_error_m"] = float(pos_error)
        metrics[key+"_error_rad"] = float(angle_error)
        if pos_error > .002 or angle_error > .02:
            raise ValueError(f"{key} mismatch: {pos_error:.6g} m, {angle_error:.6g} rad")
    rise = _field(rows, "torch_rise_m", signed=True)
    if (not torch or phase == "LOCK_TORCH") and np.abs(rise).max() > .002:
        raise ValueError("torch moved before pickup")
    if phase == "LIFT_TORCH" and abs(rise[-1]-.100) > .003:
        raise ValueError("torch lift target was not reached")
    if phase == "VERIFY_TORCH" and np.max(abs(rise-.100)) > .003:
        raise ValueError("torch did not sustain a 100 mm lift")
    metrics["last_torch_rise_m"] = float(rise[-1])
    return metrics


def guard_tools(row):
    """Stop the motion immediately if a parked or coupled tool moves out of tolerance."""
    require_seats(row)
    keys = ("gripper_mount" if row["locks"]["gripper_flange"] else "gripper_rack",
            "torch_mount" if row["locks"]["torch_flange"] else "torch_rack", "fk")
    for key in keys:
        if not 0 <= row[key+"_error_m"] <= .002 or not 0 <= row[key+"_error_rad"] <= .02:
            raise ValueError(f"{key} live pose mismatch")


def evaluate_change(rows, target, dt):
    """Return a JSON-compatible audit. Locks are simulated, not hardware inputs."""
    result = dict(status="FAILED", errors=[], phases=[], passed_phases=0,
                  simulated_clamp_verified=False, simulated_tool_change_verified=False,
                  hardware_lock_verified=False, tcp_calibration_verified=False, welding_verified=False)
    phase = "sequence"
    try:
        hold = _steps(.5, dt)
        groups = [(name, list(group)) for name, group in groupby(rows, key=lambda r: r["phase"])]
        if tuple(k for k, _ in groups) != PHASES:
            raise ValueError("incomplete or out-of-order clamp and tool change phases")
        held = rows[len(groups[0][1]):]
        summary = None
        for phase, section in groups:
            if phase in ("CLAMP_HOLD", "VERIFY_TORCH") and len(section) < hold:
                raise ValueError("insufficient hold feedback")
            if phase == "CLAMP_HOLD":
                result["clamp_gate"] = require_clamp(section, target, dt)
            if phase == "VERIFY_TORCH":
                # Include contact windows spanning the boundaries before the
                # final phase can count as passed.
                summary = _pipe(held, target, dt, clamped=True)
            metrics = _tools(section, phase)
            metrics.update(_pipe(section, target, dt, clamped=False))
            result["phases"].append(dict(phase=phase, status="PASSED", steps=len(section),
                                         elapsed_sec=len(section)*dt, **metrics))
            result["passed_phases"] += 1
        result.update(summary)
        result.update(status="PASSED_SIMULATED_TOOL_CHANGE", simulated_clamp_verified=True,
                      simulated_tool_change_verified=True, dt_sec=dt, steps=len(rows),
                      torch_rise_m=result["phases"][-1]["last_torch_rise_m"],
                      force_window_sec=_steps(.1, dt)*dt)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        result["errors"].append(f"{phase}: {exc}")
    return result
