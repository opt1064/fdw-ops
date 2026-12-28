"""Audit the live TCP trajectory in the rotating pipe's material frame."""
from itertools import groupby
import math

import numpy as np

from .pipe_fixture import PIPE_LENGTH_M, PIPE_RADIUS_M


PHASES = ("CLEAR_RACK", "ABOVE_SEAM", "APPROACH", "PREFLOW", "WELD", "POSTFLOW", "RETRACT")
GAP_M = .005
_SCALARS = ("desired_angle_rad", "fixture_rad", "mount_error_m", "mount_error_rad")


def _array(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"missing or nonfinite {name}")
    return a.astype(float, copy=False)


def _measure(row, seam_y_m):
    """Local +Y is the axis. Positive sweeps progress from +Z toward +X."""
    if not abs(seam_y_m) < PIPE_LENGTH_M/2:
        raise ValueError("seam outside tube")
    pose = _array(row["pipe_pose"], (4, 4), "pipe pose")
    tcp = _array(row["tcp_m"], (3,), "tip")
    direction = _array(row["direction"], (3,), "torch direction")
    theta, spin, mount_m, mount_rad = _array([row[k] for k in _SCALARS], (4,), "tracking feedback")
    if not 0 <= mount_m <= .002 or not 0 <= mount_rad <= .02:
        raise ValueError("torch mount mismatch")
    r = pose[:3, :3]
    if (np.max(abs(pose[3]-[0., 0., 0., 1.])) > 1e-6
            or np.max(abs(r.T @ r-np.eye(3))) > 1e-4 or np.linalg.det(r) < .9999
            or r[1, 1] < math.cos(math.radians(1.))):
        raise ValueError("invalid rigid pose or pipe axis")
    if abs(math.remainder(math.atan2(r[0, 2], r[2, 2])-spin, math.tau)) > math.radians(.2):
        raise ValueError("positioner and pipe rotation disagree")
    if abs(np.linalg.norm(direction)-1.) > .001:
        raise ValueError("expected unit torch direction")
    local = r.T @ (tcp-pose[:3, 3])
    x, y, z = local
    radial = math.hypot(x, z)
    if not radial > 1e-9 or not np.isfinite(local).all():
        raise ValueError("invalid TCP radius")
    normal = r @ np.array([x/radial, 0., z/radial])
    gap = radial-PIPE_RADIUS_M
    if abs(y) <= PIPE_LENGTH_M/2 and gap <= 0.:
        raise ValueError("TCP entered pipe envelope")
    target = np.array([math.sin(theta), 0., math.cos(theta)])*(PIPE_RADIUS_M+GAP_M)
    target[1] = seam_y_m
    tilt = math.atan2(np.linalg.norm(np.cross(direction, normal)), -direction @ normal)
    return dict(gap_m=gap, tilt_deg=math.degrees(tilt), tracking_error_m=float(np.linalg.norm(local-target)),
                axial_error_m=float(abs(y-seam_y_m)), actual_angle_rad=math.atan2(x, z),
                surface_m=(tcp-gap*normal).tolist(), normal=normal.tolist())


def _require_alignment(m):
    if (abs(m["gap_m"]-GAP_M) > .001+1e-12 or m["tilt_deg"] >= 3.
            or m["tracking_error_m"] >= .002):
        raise ValueError(f"misaligned TCP: gap {m['gap_m']:.6g} m, tilt {m['tilt_deg']:.6g} deg, "
                         f"error {m['tracking_error_m']:.6g} m")


def gate_arc(row, *, seam_y_m=0.):
    """Require live alignment before enabling visual effects for this step."""
    try:
        if row["phase"] != "WELD":
            raise ValueError("arc requested outside WELD")
        measurement = _measure(row, seam_y_m)
        _require_alignment(measurement)
        return measurement
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"incomplete arc feedback: {exc}") from exc


def _trace(section, measurements, dt):
    # Derive travelled angle from the actual TCP, including the +/-pi wrap.
    # A closed endpoint alone cannot distinguish zero, one and multiple laps.
    angle = np.unwrap([m["actual_angle_rad"] for m in measurements])
    target = np.unwrap([r["desired_angle_rad"] for r in section])
    spin = np.asarray([r["fixture_rad"] for r in section], float)
    swept = float(angle[-1]-angle[0])
    turned = float(spin[-1]-spin[0])
    if any(abs(a[-1]-a[0]-math.tau) > math.radians(1.) for a in (angle, target)):
        raise ValueError("workpiece-frame trace is not one full positive lap")
    if turned >= -math.radians(1.) or swept+turned <= math.radians(1.):
        raise ValueError("missing coordinated motion of torch and positioner")
    advance = np.diff(angle)
    speed = PIPE_RADIUS_M*advance/dt
    if (np.max(abs(advance)) > math.radians(1.) or np.max(abs(speed)) > .050
            or np.max(np.maximum.accumulate(angle)-angle) > math.radians(.1)
            or np.any(np.diff(target) < -1e-8)):
        raise ValueError("discontinuous or reversing circumferential trace")
    # Ignore the short acceleration/deceleration ramps when checking for stalls.
    interior = angle[math.ceil(.7/dt):-math.ceil(.7/dt)]
    window = math.ceil(.25/dt)
    if len(interior) <= window or np.min(interior[window:]-interior[:-window])*PIPE_RADIUS_M < .001:
        raise ValueError("insufficient continuous travel inside WELD")
    gaps = [m["gap_m"] for m in measurements]
    errors = np.array([m["tracking_error_m"] for m in measurements])
    return dict(sweep_deg=math.degrees(swept), fixture_sweep_deg=math.degrees(turned),
                torch_sweep_deg=math.degrees(swept+turned), arc_time_s=len(section)*dt,
                seam_length_m=swept*PIPE_RADIUS_M, mean_travel_speed_m_s=float(speed.mean()),
                peak_travel_speed_m_s=float(np.max(abs(speed))), min_gap_m=min(gaps), max_gap_m=max(gaps),
                mean_gap_m=float(np.mean(gaps)), max_tracking_error_m=float(errors.max()),
                rms_tracking_error_m=float(np.sqrt(np.mean(errors**2))),
                max_axial_error_m=max(m["axial_error_m"] for m in measurements),
                max_tilt_deg=max(m["tilt_deg"] for m in measurements))


def evaluate_weld(rows, dt, *, seam_y_m=0.):
    """Recompute the arc path from poses independently of visual FX or commanded motion."""
    result = dict(status="FAILED", errors=[], phases=[], passed_phases=0,
                  simulated_weld_trace_verified=False, tcp_calibration_verified=False,
                  welding_verified=False, weld_quality_verified=False)
    phase = "sequence"
    try:
        if not math.isfinite(dt) or not 0 < dt <= .05:
            raise ValueError("invalid physics step")
        groups = [(name, list(g)) for name, g in groupby(rows, key=lambda r: r["phase"])]
        if tuple(k for k, _ in groups) != PHASES:
            raise ValueError("missing, repeated or out-of-order phase")
        n = len(rows)
        times = _array([r["time_s"] for r in rows], (n,), "timestamps")
        if times[0] < 0. or np.max(abs(np.diff(times)-dt)) > 1e-6:
            raise ValueError("nonuniform or missing physics steps")
        poses = _array([r["pipe_pose"] for r in rows], (n, 4, 4), "pipe pose")
        drift = np.linalg.norm(poses[:, :3, 3]-poses[0, :3, 3], axis=1)
        if drift.max() > .002:
            raise ValueError("pipe axis translated during rotation")
        spin = _array([r["fixture_rad"] for r in rows], (n,), "fixture angle")
        if np.max(abs(np.diff(spin))) > 1.5*dt:
            raise ValueError("discontinuous positioner feedback")
        tail = math.ceil(.25/dt-1e-9)
        for phase, section in groups:
            if len(section) < tail:
                raise ValueError("insufficient phase feedback")
            if any(type(r["arc"]) not in (bool, np.bool_) or r["arc"] != (phase == "WELD")
                   for r in section):
                raise ValueError("invalid arc state")
            measurements = [_measure(row, seam_y_m) for row in section]
            if phase in ("PREFLOW", "POSTFLOW"):
                for m in measurements[-tail:]:
                    _require_alignment(m)
            if phase == "WELD":
                for m in measurements:
                    _require_alignment(m)
                result.update(_trace(section, measurements, dt))
            if phase == "RETRACT":
                result["retract_gap_m"] = measurements[-1]["gap_m"]
                if result["retract_gap_m"] < .025:
                    raise ValueError("insufficient torch clearance after arc shutdown")
            result["phases"].append(dict(phase=phase, status="PASSED", steps=len(section),
                                         elapsed_sec=len(section)*dt))
            result["passed_phases"] += 1
        result.update(status="PASSED_SIMULATED_WELD_TRACE", simulated_weld_trace_verified=True,
                      steps=n, dt_sec=dt, target_gap_m=GAP_M, seam_y_m=seam_y_m,
                      max_pipe_drift_m=float(drift.max()))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        result["errors"].append(f"{phase}: {exc}")
    return result
