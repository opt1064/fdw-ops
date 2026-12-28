"""Idealized six-axis FK fixtures, independent of Isaac and of production credentials."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from fdw_sim.visualization.handoff_reach import evaluate_handoff_candidate
from fdw_sim.visualization.mounted_arm_motion_test import _rotation
from scripts.run_poc1_level2_2 import save_handoff_geometry


def pose(x=0., y=0., z=0., flip=None):
    value = np.eye(4)
    if flip:
        value[:3, :3] = np.diag(flip)
    value[:3, 3] = [x, y, z]
    return value.tolist()


@pytest.fixture
def evidence():
    x, z = [1, -1, -1], [-1, -1, 1]
    joints = [dict(axis=axis, parent_to_joint=parent, joint_to_child=pose(flip=flip))
              for axis, parent, flip in zip("ZYYXYX", [
                  pose(z=.245), pose(), pose(z=.54, flip=x), pose(flip=z),
                  pose(x=.54, flip=x), pose(y=-.15, flip=z)], [None, None, x, z, x, z])]
    tool = _rotation("Y", np.pi/2)
    tool[0, 3] = .158
    model = dict(joint_names=[f"J{i}" for i in range(1, 7)], joint_frames=joints,
                 limits_rad=[[-3.5, 3.5]]*6, terminal_to_flange_matrix_m=pose(x=.16),
                 flange_to_tcp_candidate_matrix_m=tool.tolist())
    report = dict(status="PASSED_SIMULATED_GRASP_TRANSFER_PLACE",
                  grasp_test={"fixture": {"lift_plan": {"model": model}}})
    row = dict(status="MEASURED", payload_center_world_m=[25.1, 8.95, .28],
               destination_world_m=[24.47, 10.75, .9525], destination_vertical_gap_to_buffer_m=0.,
               part_id="part", blockers=[], physical_handoff_verified=False,
               payload=dict(shape="Cylinder", axis_world=[0, 1, 0], length_m=.525),
               reach_screen=dict(base_world_matrix_m=pose(25.1, 10.45, .85),
                                 pivot_world_m=[25.1, 10.45, 1.095], flange_radius_upper_bound_m=1.39))
    return row, report


def test_review_only_samples_hypothetical_relay(evidence, tmp_path):
    row, report = evidence
    path = tmp_path / "transfer.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    sim = SimpleNamespace(config=SimpleNamespace(log_dir=tmp_path),
                          visualizer=SimpleNamespace(handoff_geometry_reports=[row]))
    result, = json.loads(save_handoff_geometry(sim, path).read_text(encoding="utf-8"))
    assert "center_beyond_measured_tool_reach" in result["blockers"]
    candidate = result["candidate"]
    assert candidate["status"] == "IK_CANDIDATE_ONLY"
    assert candidate["minimum_center_pick_shortfall_m"] == pytest.approx(.15911, abs=1e-5)
    assert not any(candidate[k] for k in ("physical_handoff_verified", "motion_commands_issued",
                                          "collision_verified", "tcp_calibration_verified"))
    assert not result["physical_handoff_verified"]
    assert candidate["sample_count"] == len(candidate["sampled_joint_angles_rad"]) == 85
    assert candidate["max_adjacent_joint_delta_deg"] < 1.1
    # Check all waypoints against a separate direct FK for this idealized arm.
    for idx, q in enumerate(candidate["sampled_joint_angles_rad"]):
        t = np.array(pose(25.1, 10.45, 1.095))
        for axis, angle, translation in zip("ZYYXYX", np.array(q)*[1, 1, -1, -1, -1, -1],
                [pose(), pose(z=.54), pose(), pose(x=.54), pose(y=-.15), pose(x=.318)]):
            t = t @ _rotation(axis, angle) @ translation
        expected = [24.47, 10.15 + .01*min(60, max(0, idx-12)), .9525 + .01*min(idx, 12, 84-idx)]
        np.testing.assert_allclose(t[:3, 3], expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(t[:3, 0], [0., 0., -1.], atol=1e-6, rtol=0)


@pytest.mark.parametrize("fault", ["bad_limit", "out_of_reach", "frame", "radius", "tilted", "failed_trial"])
def test_incomplete_or_incompatible_data_never_yields_ik_candidate(evidence, fault):
    row, report = evidence
    model = report["grasp_test"]["fixture"]["lift_plan"]["model"]
    if fault == "bad_limit":
        model["limits_rad"][0][0] = float("nan")
    if fault == "frame":
        model["joint_frames"][3]["parent_to_joint"][2][2] = 1.2
    if fault == "radius":
        row["reach_screen"]["flange_radius_upper_bound_m"] += .1
    if fault == "out_of_reach":
        row["destination_world_m"][0] += 10
    if fault == "tilted":
        row["payload"]["axis_world"] = [0., 0., 1.]
    if fault == "failed_trial":
        report["status"] = "FAILED"
    result = evaluate_handoff_candidate(row, report)
    assert result["status"] == "UNAVAILABLE" and result["error"]
    assert not result["physical_handoff_verified"] and "sampled_joint_angles_rad" not in result
    json.dumps(result, allow_nan=False)


def test_inside_optimistic_radius_does_not_certify_pick(evidence):
    row, report = evidence
    row["payload_center_world_m"] = row["destination_world_m"]
    result = evaluate_handoff_candidate(row, report)
    assert result["direct_center_pick"] == "UNDETERMINED" and not result["physical_handoff_verified"]
