"""Use small synthetic phase files, independent of the full Isaac archive."""
import gzip
import hashlib
import json
import math

import numpy as np
import pytest

from fdw_sim.visualization.auto_reference import load_reference
from fdw_sim.visualization.auto_replay import Replay, _track
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M


def _fixture(tmp_path):
    ref = load_reference()
    motions = [
        (1, "SUPPLY", "INFEED_SETTLE", 0),
        (1, "VISION", "RGB_SCAN", 10),
        (2, "TRACE", "WELD", 20),
        (4, "TRACE", "WELD", 30),
    ]
    source = tmp_path/"parallel.json"
    directory = source.with_suffix(".ticks")
    directory.mkdir()
    phases = []
    for i, (cycle, group, phase, angle) in enumerate(motions):
        phases.append(dict(cycle=cycle, group=group, phase=phase, begin=i*24, end=(i+1)*24))
        with gzip.open(directory/f"{i:04d}.jsonl.gz", "wt", encoding="utf-8") as f:
            for tick in range(1, 25):
                q = [angle+tick/24]*6
                axis = [-1, 0, 0] if group == "VISION" else [0, 1, 0]
                f.write(json.dumps(dict(group=group, phase=phase, q_rad=q, receiver_rad=q,
                                        center_m=[i, 0, .1], axis=axis))+"\n")
    source.write_text(json.dumps(dict(status="PASSED_SIMULATED_PARALLEL_LINE", errors=[],
                                      dt_sec=1/120, sequence=phases, survey=ref["survey"],
                                      mobile_seat_m=[-1.08, 0, -.096])), encoding="utf-8")
    scheduled = [
        dict(phases[0], begin=0, end=24, part_id="TUBE_01", attempt=1),
        dict(group="SUPPLY", phase="SUPPLY_TRANSPORT", carrier="A",
             begin=24, end=3420, part_id="TUBE_01", attempt=1),
        dict(phases[1], begin=3600, end=3624, part_id="TUBE_01", attempt=1),
        dict(phases[2], begin=3600, end=3624, part_id="TUBE_05", attempt=1),
        dict(phases[3], begin=3720, end=3744, part_id="TUBE_01", attempt=2),
    ]
    return dict(status="PASSED_SCHEDULED_LINE", hz=120, sequence=scheduled,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()), source


def test_independent_arms_interpolation_seek_and_idle(tmp_path):
    report, source = _fixture(tmp_path)
    replay = Replay(report, source)
    assert replay.state(31.1)["q"][0] == 30.5
    state = replay.state(30.15)
    assert state["weld"]["u"] == state["receiver"]["u"] == .75
    assert state["weld"]["part_id"] == "TUBE_05"
    assert np.allclose(state["q"], 20.75)
    assert np.allclose(state["receiver_rad"], 10.75)
    assert state["tubes"]["TUBE_01"][3] == pytest.approx(math.pi/2)
    idle = replay.state(30.2)
    assert idle["weld"] is idle["receiver"] is None
    assert np.allclose(idle["q"], 21.)
    assert np.allclose(idle["receiver_rad"], 11.)
    with pytest.raises(ValueError):
        replay.state(float("nan"))


def test_loaded_pose_tracks_carrier_in_local_frame_including_dock_wait(tmp_path):
    replay = Replay(*_fixture(tmp_path))
    for sec in (15, 29):
        state = replay.state(sec)
        x, y, yaw = state["carriers"]["A"]
        assert np.allclose(state["tubes"]["TUBE_01"], [
            x-PIPE_BASE_XYZ_M[0], y-PIPE_BASE_XYZ_M[1], -.096, yaw])


def test_missing_or_mismatched_source(tmp_path):
    report, source = _fixture(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        Replay(dict(report, source_sha256="other"), source)
    with pytest.raises(ValueError, match="invalid data"):
        _track(source.with_suffix(".ticks")/"0000.jsonl.gz", dict(report["sequence"][0], end=25))
