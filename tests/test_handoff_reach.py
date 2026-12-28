"""Idealized six-axis FK fixtures, independent of Isaac and of production credentials."""
import json
from itertools import product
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
    assert candidate["jaw_alignment"]["status"] == "UNAVAILABLE"
    assert "center-only" in candidate["jaw_alignment"]["error"]
    assert candidate["staging_tcp_world_m"] == candidate["staging_center_world_m"]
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


@pytest.fixture
def jaws(evidence):
    row, report = evidence
    row["payload"].update(transverse_diameters_m=[.105, .105], half_height_world_m=.0525)

    def snapshot(angle, gap, height, phase="close"):
        # In TCP coordinates the pads close along Y and approach along +Z.
        pads = [list(product([-.01, .01], [side*gap/2, side*(gap/2+.02)],
                             [height-.032, height+.032])) for side in (1, -1)]
        return dict(phase=phase, measured_gripper_rad=angle, pads_tcp_m=pads,
                    all_corners_tcp_m=pads[0]+pads[1])

    report["grasp_test"]["fixture"]["jaw_geometry"] = [
        snapshot(.08, .132, .022, "open"), snapshot(.23, .106, .029),
        snapshot(.24, .104, .031), snapshot(.25, .102, .033)]
    return row, report


def test_new_cradle_samples_the_actual_west_dock_and_requires_a_measured_offset(jaws):
    row, report = jaws
    row.update(pipe_cradle={}, payload_center_world_m=[23.23, 10.10, .754])
    row["reach_screen"].update(base_world_matrix_m=pose(24.31, 10.10, .85),
                               pivot_world_m=[24.31, 10.10, 1.095])
    result = evaluate_handoff_candidate(row, report)
    assert result["status"] == "VERTICAL_PICK_IK_ONLY"
    assert "staging_center_world_m" not in result
    assert result["dock_tcp_world_m"] == pytest.approx([23.23, 10.10, .784])
    assert result["sample_count"] == 101 and not result["physical_handoff_verified"]
    del report["grasp_test"]["fixture"]["jaw_geometry"]
    assert evaluate_handoff_candidate(row, report)["status"] == "UNAVAILABLE"


def test_pad_height_correction_preserves_pipe_position_and_unverified_scope(jaws):
    row, report = jaws
    original = json.dumps(jaws)
    result = evaluate_handoff_candidate(row, report)
    assert json.dumps(jaws) == original
    assert result["status"] == "IK_CANDIDATE_ONLY" and result["sample_count"] == 85
    jaw = result["jaw_alignment"]
    assert jaw["status"] == "MEASURED_CANDIDATE" and jaw["sample_count"] == 3
    assert jaw["open_gap_m"] == pytest.approx(.132)
    assert jaw["minimum_open_side_clearance_m"] == pytest.approx(.0135)
    assert jaw["minimum_support_clearance_before_m"] == pytest.approx(-.0105)
    assert jaw["minimum_support_clearance_after_m"] == pytest.approx(.0195)
    assert jaw["tcp_height_offset_m"] == pytest.approx(.030)
    assert 0 < result["minimum_aligned_pick_shortfall_m"] < result["minimum_center_pick_shortfall_m"]
    assert result["staging_center_world_m"] == pytest.approx([24.47, 10.15, .9525])
    assert result["staging_tcp_world_m"] == pytest.approx([24.47, 10.15, .9825])
    assert result["destination_tcp_world_m"] == pytest.approx([24.47, 10.75, .9825])
    assert result["dock_to_staging_horizontal_m"] == pytest.approx(np.hypot(.63, 1.2))
    assert result["dock_to_staging_vertical_m"] == pytest.approx(.6725)
    assert not any(result[key] for key in ("collision_verified", "physical_handoff_verified",
                                          "dock_to_staging_verified", "motion_commands_issued"))
    # Rebuild the IK end pose from the joints to check the actual offset.
    actual = np.array(pose(25.1, 10.45, 1.095))
    for axis, angle, translation in zip("ZYYXYX", np.array(result["sampled_joint_angles_rad"][-1])*[1, 1, -1, -1, -1, -1],
            [pose(), pose(z=.54), pose(), pose(x=.54), pose(y=-.15), pose(x=.318)]):
        actual = actual @ _rotation(axis, angle) @ translation
    np.testing.assert_allclose(actual[:3, 3], result["destination_tcp_world_m"], atol=1e-6, rtol=0)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("fault", ["opening", "asymmetry", "unbracketed", "diameter", "corners", "nonfinite",
                                   "support", "inventory", "malformed"])
def test_invalid_or_interfering_jaws_do_not_fall_back_to_center_ik(jaws, fault):
    row, report = jaws
    snapshots = report["grasp_test"]["fixture"]["jaw_geometry"]
    if fault == "opening":
        row["payload"].update(transverse_diameters_m=[.14, .14], half_height_world_m=.07)
    elif fault == "asymmetry":
        pads = np.array(snapshots[0]["pads_tcp_m"])
        pads[:, :, 1] += .014
        snapshots[0]["pads_tcp_m"] = pads.tolist()
    elif fault == "unbracketed":
        del snapshots[2:]
    elif fault == "diameter":
        row["payload"]["transverse_diameters_m"][1] = .103
    elif fault == "corners":
        snapshots[1]["all_corners_tcp_m"].pop()
    elif fault == "nonfinite":
        snapshots[1]["measured_gripper_rad"] = float("nan")
    elif fault == "inventory":
        snapshots[0]["all_corners_tcp_m"] += [[0, 0, 0]]*8
    elif fault == "malformed":
        report["grasp_test"]["fixture"]["jaw_geometry"] = {}
    else:
        for sample in snapshots:
            sample["all_corners_tcp_m"] += [[0, 0, .09]]*8
    result = evaluate_handoff_candidate(row, report)
    assert result["status"] == "UNAVAILABLE" and "sampled_joint_angles_rad" not in result
    assert result["jaw_alignment"]["status"] == (
        "EXCLUDED_BY_GEOMETRY" if fault in ("opening", "asymmetry", "support") else "UNAVAILABLE")
    json.dumps(result, allow_nan=False)
