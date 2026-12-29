"""Replay gate compares decisions and rack evidence while allowing floating-point roundoff."""
import copy

import pytest

from scripts import replay_sort_transfer as replay
from fdw_sim.visualization.sort_evidence import SortEvidence
from fdw_sim.visualization.sort_racks import RACKS
from test_sort_evidence import DT, measurements, orders


def test_cross_platform_roundoff_only():
    assert replay._same([{"n": 1.1587790527277662}], [{"n": 1.1587790527277664}])
    assert not replay._same([{"n": 1.158779}], [{"n": 1.158780}])
    assert not replay._same({"ok": True}, {"ok": 1})
    assert not replay._same(["REJECT"], ["SHIPPING"])
    assert not replay._same({"n": 3.}, {"n": 3., "error": 1})


def test_optical_and_physical_records_must_agree(monkeypatch, tmp_path):
    expected = orders()
    monkeypatch.setattr(replay, "load_orders", lambda path: expected)
    audit = SortEvidence(expected, DT)
    samples = []
    for row in measurements():
        row.update(q_rad=[0.]*6, mount_error_m=.0001, fk_error_m=.00001)
        audit.update(row)
        samples.append(row)
    racks = {k: dict(center_parent_m=list(v), support_paths=[f"{k}/{i}" for i in range(4)])
             for k, v in RACKS.items()}
    parts = [dict(block_path=f"/Tube{i}", mass_kg=.25, pipe_attachment=False,
                  pipe_pose_writes_during_test=False, target_support_path="/World/SortRacks/"+o["rack"],
                  target_support_paths=racks[o["rack"]]["support_paths"]) for i, o in enumerate(expected)]
    path = tmp_path/"bead_inspection_test.json"
    report = dict(status="PASSED_SIMULATED_SORT_TRANSFER", errors=[], bead_report=path.name,
                  orders=copy.deepcopy(expected), pipe_attachment=False, pipe_pose_writes_during_test=False,
                  physics=dict(completed_physics_steps=len(samples), manual_step_failed=False),
                  fixtures=parts, dt_sec=DT, samples=samples, racks=racks, **audit.finish())
    assert replay.replay(report, path)["verified_steps"] == len(samples)
    with pytest.raises(ValueError):
        replay.replay(report, path.with_name("other.json"))
    for obj, field, invalid in [
            (report["orders"][0], "verdict", "PASS"), (report["occupancy"], "SHIPPING", "A"),
            (parts[0], "block_path", parts[2]["block_path"]), (parts[0], "target_support_paths", []),
            (samples[412], "fk_error_m", .005), (report["physics"], "completed_physics_steps", 2)]:
        previous = obj[field]
        obj[field] = invalid
        with pytest.raises(ValueError):
            replay.replay(report, path)
        obj[field] = previous
