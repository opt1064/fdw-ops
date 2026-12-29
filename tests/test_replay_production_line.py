"""Reject missing samples, cross-stage discontinuities and substituted records."""
import json
import math

import pytest

from scripts import replay_production_line as audit


def _schedule_report():
    plan = audit.sequence(audit.SupplyRoute(), audit.InspectionRoute())
    samples = []
    for group, phase, duration in plan:
        if group == "VISION":
            scan = len(samples)
        for _ in range(round(duration/audit.DT)):
            samples.append(dict(group=group, phase=phase, time_s=(len(samples)+1)*audit.DT))
    return dict(sequence=json.loads(json.dumps(plan)), dt_sec=audit.DT, scan_step=scan, samples=samples,
                physics=dict(completed_physics_steps=len(samples), manual_step_failed=False,
                             physics_step_backend="direct_physx_simulate_fetch",
                             explicit_physics_time_sec=len(samples)*audit.DT))


def _sections(report):
    return audit._schedule(report, audit.SupplyRoute(), audit.InspectionRoute())


def test_live_schedule_and_camera_pause_are_mandatory():
    data = _schedule_report()
    sections = _sections(data)
    assert list(sections) == ["SUPPLY", "LOAD", "COUPLE", "TRACE", "RETURN", "RELEASE", "DELIVER",
                              "CLEAR", "SORT"]
    assert sections["SORT"][0] is data["samples"][data["scan_step"]]
    for invalid in (dict(scan_step=data["scan_step"]-1), dict(samples=data["samples"][:-1]),
                    dict(sequence=data["sequence"][:-1]), dict(dt_sec=.01),
                    dict(physics=dict(data["physics"], manual_step_failed=True))):
        with pytest.raises(ValueError):
            _sections(dict(data, **invalid))
    data["samples"][data["scan_step"]]["time_s"] += audit.DT
    with pytest.raises(ValueError, match="phase or time"):
        _sections(data)


def _row():
    return dict(group="CLEAR", q_rad=[0.]*6, receiver_rad=[0.]*6, center_m=[.1, 0., 0.], tcp_m=[0.]*3,
                axis=[0., 1., 0.], cradle_m=[.2, 0., 0.], yaw_rad=0., pads_n=[0.]*2,
                source_n=[0.]*4, target_n=[.8]*4, clamp_n=[0.]*4, cradle_n=[0.]*4, infeed_n=[0.]*4,
                rack_n={name: [0.]*4 for name in audit.RACKS}, other_n=0.)


@pytest.mark.parametrize("changes", [
    dict(center_m=[.4, 0., 0.]), dict(axis=[0., -1., 0.]), dict(q_rad=[math.inf]*6),
    dict(receiver_rad=[0., 0., 0., 0., 0., math.tau]), dict(pads_n=[-.01, 0.]),
    dict(clamp_n=[.2]*3), dict(other_n=.2), dict(rack_n={}),
    dict(rack_n={name: [.1]*4 for name in audit.RACKS}),
])
def test_cross_boundary_discontinuities_and_contact_substitution(changes):
    start, end = _row(), _row()
    audit._feedback([start, end])
    with pytest.raises(ValueError):
        audit._feedback([start, dict(end, **changes)])


def test_summary_requires_matching_rack_identity_and_status():
    audit._match(dict(x=.001), dict(x=.001+1.e-15), "position")
    for expected, saved in (({"REJECT": "TUBE_01"}, {"SHIPPING": "TUBE_01"}),
                            (False, 0), (.001, .002), ({"score": .9}, {"score": math.nan})):
        with pytest.raises(ValueError, match="mismatch"):
            audit._match(expected, saved, "summary")
    with pytest.raises(ValueError, match="did not complete"):
        audit.replay({"status": "FAILED"}, None)


def test_calibration_must_describe_same_tube_before_pixel_replay(tmp_path):
    clear = [dict(_row(), center_m=audit.SEAT, axis=[-1., 0., 0.]) for _ in range(2)]
    clear[1]["receiver_rad"][-1] = -math.tau
    pose = [[0., -1., 0., audit.SEAT[0]], [1., 0., 0., audit.SEAT[1]],
            [0., 0., 1., audit.SEAT[2]], [0., 0., 0., 1.]]
    report = dict(station={"camera_path": "/World/InspectionBench/Head/Camera"},
                  calibration=dict(camera_to_scene=pose, measured_pipe_pose_m=pose),
                  fixture=dict(block_path="/World/TUBE_01"), scan=dict(pipe_path="/World/TUBE_02"))
    with pytest.raises(ValueError, match="identity"):
        audit._vision(report, clear, tmp_path, False)
