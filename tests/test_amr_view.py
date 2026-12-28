"""A camera may observe transport, including concurrent vehicles, without controlling it."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fdw_sim.cells.material.material_cell import AMR
from fdw_sim.visualization.amr_view import VehicleView, vehicle_snapshot


def test_vehicle_snapshot_isolated_from_subsequent_state():
    fleet = [AMR("A", position=(2., 3.)), AMR("B", position=(9., 9.), phase="returning",
                                              parking_position=(6., 5.))]
    snap = vehicle_snapshot(fleet, "B", 1.5)
    fleet[1].position = (6., 5.)
    assert snap["center_xy_m"] == [9., 9.]
    assert snap["vehicles"][1]["parking_error_m"] == 5.
    assert snap["vehicles"][0]["phase"] == "parked"
    assert vehicle_snapshot(fleet, "B", 2.)["vehicles"][1]["parking_error_m"] == 0
    for invalid in ([], [fleet[0]], [fleet[1]] * 2, [AMR("B", position=(float("nan"), 0))]):
        with pytest.raises(ValueError):
            vehicle_snapshot(invalid, "B", 0.)


def test_six_fps_recording_preserves_60hz_transport_steps(tmp_path, monkeypatch):
    from fdw_sim.visualization.transfer_view import TransferCapture
    import sys

    def write_sample(viewport, path):
        from pathlib import Path
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\0IEND\xaeB\x60\x82")

    monkeypatch.setitem(sys.modules, "omni.kit.viewport.utility",
                        SimpleNamespace(capture_viewport_to_file=write_sample))
    view = VehicleView.__new__(VehicleView)
    view.amrs, view.focus, view.frames, view.error = [AMR("A")], "A", [], None
    view._aim = Mock()
    view.capture = TransferCapture(None, tmp_path / "sample.frames", 1/60, fps=6)
    with pytest.raises(ValueError):
        TransferCapture(None, tmp_path / "invalid.frames", 1/61, fps=6)
    for i in range(21):
        view.amrs[0].position = (i, 0.)
        view.tick(1/60, i/60)
    app = Mock()
    view.finish(app)
    app.update.assert_not_called()
    assert view._aim.call_count == 21
    record = json.loads((tmp_path / "sample.json").read_text(encoding="utf-8"))
    assert record["complete"] and record["saved"] == 2 and record["fps"] == 6
    assert [row["center_xy_m"][0] for row in record["frames"]] == [9., 19.]
    assert [row["sim_time_sec"] for row in record["frames"]] == pytest.approx([1/6, 2/6])
    assert not record["physical_contact_verified"]
