"""Offline geometry checks. No actuator, scene writes, or pickup authorization."""
import math

import numpy as np

from fdw_sim.visualization.mounted_arm_motion_test import _rotation


def _pose(value):
    t = np.asarray(value, float)
    if (t.shape != (4, 4) or not np.isfinite(t).all() or
            not np.allclose(t[3], [0, 0, 0, 1]) or
            not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6) or
            np.linalg.det(t[:3, :3]) < 0):
        raise ValueError("invalid rigid frame")
    return t


def _ik(chain, base, tool, limits, goal, seed):
    """Damped least squares with a bounded step. Nonconvergence is inconclusive."""
    q = np.clip(seed, *limits.T)
    for _ in range(100):
        t = base
        axes, centers = [], []
        for angle, (axis, frame, inverse) in zip(q, chain):
            t = t @ frame
            axes.append(t[:3, "XYZ".index(axis)])
            centers.append(t[:3, 3])
            t = t @ _rotation(axis, angle) @ inverse
        tcp = t @ tool
        delta = goal[:3, 3] - tcp[:3, 3]
        rot = goal[:3, :3] @ tcp[:3, :3].T
        skew = np.array([rot[2, 1]-rot[1, 2], rot[0, 2]-rot[2, 0], rot[1, 0]-rot[0, 1]]) / 2
        sine = np.linalg.norm(skew)
        angle = math.atan2(sine, (np.trace(rot) - 1) / 2)
        if np.linalg.norm(delta) <= 1e-6 and angle <= 1e-6:
            return q, float(np.linalg.norm(delta)), angle
        error = np.r_[delta, skew * (angle / max(sine, 1e-10))]
        jac = np.column_stack([np.cross(axes, tcp[:3, 3] - centers), axes]).T
        dq = jac.T @ np.linalg.solve(jac @ jac.T + .002 * np.eye(6), error)
        q = np.clip(q + dq / max(1., np.max(np.abs(dq)) / .2), *limits.T)
    raise ValueError("no converged pose with this seed")


def _jaw_alignment(snapshots, payload, rotation, buffer_gap):
    """Project unloaded extent corners onto the hypothetical horizontal support.

    The part stays on its authored centerline. Interpolate only the TCP height
    at the first pair of samples bracketing the pipe diameter. Bound clearance
    using the actual measured corners through both ends of that bracket.
    """
    result = dict(status="UNAVAILABLE", sample_count=0,
                  scope="unloaded sampled bounds above flat supports, no contact or continuous sweep")
    if snapshots is None or (isinstance(snapshots, list) and not snapshots):
        return dict(result, error="no jaw geometry; center-only IK")
    try:
        if not isinstance(snapshots, list):
            raise ValueError("jaw geometry must be a list of measurements")
        diameters = np.asarray(payload["transverse_diameters_m"], float)
        if (diameters.shape != (2,) or not np.isfinite(diameters).all() or min(diameters) <= 0
                or abs(diameters[0]-diameters[1]) > 1e-5
                or not math.isclose(2*payload["half_height_world_m"], diameters[0], abs_tol=1e-5)):
            raise ValueError("expected a circular pipe with consistent diameter and height")
        diameter = float(max(diameters))
        result["pipe_diameter_m"] = diameter
        lowest = math.inf
        for i, sample in enumerate(snapshots):
            angle = float(sample["measured_gripper_rad"])
            pads = np.asarray(sample["pads_tcp_m"], float)
            corners = np.asarray(sample["all_corners_tcp_m"], float)
            if (sample["phase"] != ("close" if i else "open") or not math.isfinite(angle)
                    or pads.shape != (2, 8, 3) or not np.isfinite(pads).all()
                    or corners.ndim != 2 or corners.shape[1] != 3 or len(corners) < 16
                    or len(corners) % 8 or (i and len(corners) != corner_count)
                    or not np.isfinite(corners).all()):
                raise ValueError("invalid open/closing jaw snapshot")
            corner_count = len(corners)
            pads = pads @ rotation.T
            if np.any(np.ptp(pads, axis=1) <= 0):
                raise ValueError("empty fingertip extent")
            left, right = sorted(pads, key=lambda pad: pad[:, 0].mean())
            a, b = float(max(left[:, 0])), float(min(right[:, 0]))
            gap, height = b-a, -float(pads[:, :, 2].mean())
            if not all(map(math.isfinite, (gap, height))):
                raise ValueError("nonfinite projected fingertip bounds")
            lowest = min(lowest, float((corners @ rotation[2]).min()), float(pads[:, :, 2].min()))
            result["sample_count"] = i+1
            if i == 0:
                margin = min(-a, b) - diameter/2
                result.update(open_gap_m=gap, minimum_open_side_clearance_m=margin)
                if margin <= 0:
                    return dict(result, status="EXCLUDED_BY_GEOMETRY", error="opened pads do not clear pipe")
            elif gap <= diameter:
                if angle <= last_angle or gap <= 0:
                    raise ValueError("invalid jaw closure around target diameter")
                fraction = (last_gap-diameter)/(last_gap-gap)
                shift = last_height + fraction*(height-last_height)
                # Orientation is fixed, and lift/carry never go below either
                # endpoint. Staging assumes a tangent support at the pipe bottom.
                before = lowest + payload["half_height_world_m"] + min(0., buffer_gap)
                after = before + shift
                result.update(tcp_height_offset_m=shift, bracketing_gaps_m=[last_gap, gap],
                              minimum_support_clearance_before_m=before,
                              minimum_support_clearance_after_m=after)
                if after <= 0:
                    return dict(result, status="EXCLUDED_BY_GEOMETRY", error="gripper bounds reach support plane")
                return dict(result, status="MEASURED_CANDIDATE")
            last_angle, last_gap, last_height = angle, gap, height
        raise ValueError("unloaded close samples do not bracket pipe diameter")
    except (KeyError, TypeError, ValueError) as exc:
        return dict(result, error=str(exc))


def evaluate_handoff_candidate(row, transfer):
    """Screen a west-dock vertical path or the legacy hypothetical front support.

    The proposed support is not present in the workshop. No path from the AMR
    to that support or from the initial robot pose to the pickup is assumed.
    """
    result = dict(status="UNAVAILABLE", motion_commands_issued=False, collision_verified=False,
                  dock_to_staging_verified=False,
                  physical_handoff_verified=False, tcp_calibration_verified=False,
                  scope="hypothetical staging support to input only; no AMR unloading, approach, "
                        "contact, self-collision, environment collision or dynamics check")
    try:
        if row["status"] != "MEASURED" or transfer["status"] != "PASSED_SIMULATED_GRASP_TRANSFER_PLACE":
            raise ValueError("completed transfer and measured dock required")
        fixture = transfer["grasp_test"]["fixture"]
        model = fixture["lift_plan"]["model"]
        screen = row["reach_screen"]
        base = _pose(screen["base_world_matrix_m"])
        limits = np.asarray(model["limits_rad"], float)
        chain = [(j["axis"], _pose(j["parent_to_joint"]), _pose(j["joint_to_child"]))
                 for j in model["joint_frames"]]
        if (model["joint_names"] != [f"J{i}" for i in range(1, 7)] or len(chain) != 6 or
                any(axis not in ("X", "Y", "Z") for axis, _, _ in chain) or
                limits.shape != (6, 2) or not np.isfinite(limits).all() or
                np.any(limits[:, 0] >= limits[:, 1])):
            raise ValueError("invalid arm snapshot")
        flange = _pose(model["terminal_to_flange_matrix_m"])
        offset = _pose(model["flange_to_tcp_candidate_matrix_m"])
        pivot = (base @ chain[0][1])[:3, 3]
        links = [c[1] for c in chain[1:]] + [flange]
        radius = sum(np.linalg.norm((joint[2] @ frame)[:3, 3]) for joint, frame in zip(chain, links))
        if (not np.allclose(pivot, screen["pivot_world_m"], atol=1e-5, rtol=0) or
                not math.isclose(radius, screen["flange_radius_upper_bound_m"], abs_tol=1e-5)):
            raise ValueError("fixture and workshop chain measurements disagree")
        length = float(np.linalg.norm(offset[:3, 3]))
        distance = math.dist(pivot, row["payload_center_world_m"])
        if not math.isfinite(distance) or length <= 0:
            raise ValueError("invalid tool length or dock distance")
        shortfall = float(max(0., distance - radius - length))
        result.update(flange_to_tcp_candidate_m=length, minimum_center_pick_shortfall_m=shortfall,
                      direct_center_pick="EXCLUDED_BY_DISTANCE" if shortfall > 1e-5 else "UNDETERMINED")

        payload = row["payload"]
        if (payload["shape"] != "Cylinder" or not np.allclose(payload["axis_world"], [0, 1, 0]) or
                not np.allclose(base[:3, :3], np.eye(3), atol=1e-5) or
                not 0 < payload["length_m"] <= .6 or
                not abs(row["destination_vertical_gap_to_buffer_m"]) <= 1e-5):
            raise ValueError("candidate designed for horizontal Y pipes and aligned workshop only")
        goal = np.eye(4)
        # Approach from above with the pad closing direction along world X.
        goal[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
        goal[:3, 3] = row["destination_world_m"]
        _pose(goal)
        snapshots = fixture.get("jaw_geometry")
        jaws = _jaw_alignment(snapshots, payload, goal[:3, :3], row["destination_vertical_gap_to_buffer_m"])
        result["jaw_alignment"] = jaws
        if snapshots is not None and snapshots != [] and jaws["status"] != "MEASURED_CANDIDATE":
            raise ValueError(jaws["error"])
        shift = jaws.get("tcp_height_offset_m", 0.)
        if jaws["status"] == "MEASURED_CANDIDATE":
            dock_tcp = np.asarray(row["payload_center_world_m"], float) + [0., 0., shift]
            result["minimum_aligned_pick_shortfall_m"] = max(0., math.dist(dock_tcp, pivot) - radius - length)
        if "pipe_cradle" in row:
            from fdw_sim.visualization.pipe_lift import vertical_path, APPROACH_M, LIFT_M
            result["scope"] = "vertical dock IK only; no contact, collision or transfer check"
            if jaws["status"] != "MEASURED_CANDIDATE":
                raise ValueError("pipe dock requires the measured jaw sweep")
            path = vertical_path(chain, base, flange @ offset, limits,
                                 row["payload_center_world_m"], tcp_z=shift)
            result.update(status="VERTICAL_PICK_IK_ONLY", sample_count=len(path),
                          lift_m=LIFT_M, open_approach_m=APPROACH_M,
                          dock_tcp_world_m=dock_tcp.tolist(), sampled_joint_angles_rad=path.tolist(),
                          max_adjacent_joint_delta_deg=float(np.rad2deg(np.abs(np.diff(path, axis=0))).max()))
            return result
        pick = goal.copy()
        pick[1, 3] -= .6
        delta = pick[:3, 3] - row["payload_center_world_m"]
        result.update(staging_center_world_m=pick[:3, 3].tolist(), lift_m=.12, carry_m=.6,
                      dock_to_staging_horizontal_m=math.hypot(*delta[:2]),
                      dock_to_staging_vertical_m=float(delta[2]))
        goal[2, 3] += shift
        pick[2, 3] += shift
        result.update(staging_tcp_world_m=pick[:3, 3].tolist(), destination_tcp_world_m=goal[:3, 3].tolist())
        high, across = pick.copy(), goal.copy()
        high[2, 3] += .12
        across[2, 3] += .12
        seed = np.deg2rad([30, 0, 160, 0, 90, -90])
        samples, errors = [], []
        for a, b, segments in ((pick, high, 12), (high, across, 60), (across, goal, 12)):
            for index in range(1 if samples else 0, segments + 1):
                target = a + (b - a) * (index / segments)
                seed, xyz_error, angle_error = _ik(chain, base, flange @ offset, limits, target, seed)
                if samples and np.max(np.abs(seed - samples[-1])) > math.radians(5):
                    raise ValueError("joint discontinuity in sampled path")
                samples.append(seed)
                errors.append((xyz_error, angle_error))
        result.update(status="IK_CANDIDATE_ONLY", sample_count=len(samples),
                      max_position_residual_m=max(x[0] for x in errors),
                      max_rotation_residual_rad=max(x[1] for x in errors),
                      max_adjacent_joint_delta_deg=float(np.rad2deg(np.abs(np.diff(samples, axis=0))).max()),
                      sampled_joint_angles_rad=np.asarray(samples).tolist())
    except (KeyError, IndexError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        result["error"] = str(exc)
    return result
