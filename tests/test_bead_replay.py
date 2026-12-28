"""Recalculate saved optical evidence and reject altered data."""
import numpy as np
from PIL import Image
import pytest

from fdw_sim.cells.inspection.bead_disposition import run_disposition
from fdw_sim.cells.inspection.bead_vision import measure, summarize, N
from scripts.replay_bead_inspection import replay
from test_bead_vision import CAL, image


@pytest.mark.parametrize("mode", ["variable_latency", "stalled", "skipped"])
def test_only_advance_after_current_exposure(tmp_path, mode):
    from types import SimpleNamespace
    from scripts.run_bead_inspection import scan

    class Camera:
        requested = 0
        previous = 0

        def read(self, settle):
            i = self.requested
            if mode == "stalled" and i == 2:
                return [image(1)]
            if mode == "skipped" and i == 2:
                return [image(3)]
            # Vary latency mid-turn, including the final return to index zero.
            visible = self.previous if i % 3 != 1 else i
            self.previous = i
            return [image(visible % 180)]

        def set_angle(self, angle):
            self.requested = int(angle / 2)

    cam = Camera()
    app = SimpleNamespace(is_running=lambda: True)
    station = SimpleNamespace(active=cam, calibration=CAL, select=lambda _: None, move_view=lambda _: None)
    (tmp_path/"strips").mkdir()
    if mode != "variable_latency":
        expected = "camera stalled" if mode == "stalled" else "optical index mismatch"
        with pytest.raises(ValueError, match=expected):
            scan(app, cam, station, 0, tmp_path, None)
        assert cam.requested == 2
        return
    result = scan(app, cam, station, 0, tmp_path, None)
    assert result["duplicate_exposures_discarded"] == 120
    assert result["closure_sector"] == 0 and result["sectors"] == 180
    assert all(o["command_deg"] == o["rotation_deg"] for o in result["observations"])


def test_strip_replay_and_integrity(tmp_path):
    strips = tmp_path/"strips"
    strips.mkdir()
    scans = []
    for i, gap in enumerate([17, 0, 6]):
        rows = []
        for j in range(N):
            rgb = image(j, 0 if j < gap else 22)
            row = measure(rgb, CAL)
            serial = i*N+j
            y = row["sample_y_px"]
            Image.fromarray(rgb[y-3:y+4]).save(strips/f"{serial:05d}.png")
            rows.append(dict(row, image_index=serial))
        scans.append(dict(part_id=str(i), observations=rows, **summarize(rows)))
    report = dict(status="PASSED_SIMULATED_BEAD_INSPECTION", errors=[], camera=CAL, scans=scans,
                  disposition=run_disposition(scans))
    assert [r["verdict"] for r in replay(report, tmp_path, strips=True)["results"]] == [
        "FAIL", "PASS", "REWORK"]
    scans[0]["score"] = 1.
    with pytest.raises(ValueError, match="inconsistent scan"):
        replay(report, tmp_path, strips=True)
    Image.fromarray(np.zeros((7, 960, 3), np.uint8)).save(strips/"00000.png")
    with pytest.raises(ValueError, match="index band"):
        replay(report, tmp_path, strips=True)
