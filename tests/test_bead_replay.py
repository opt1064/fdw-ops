"""Recalculate saved optical evidence and reject altered data."""
import numpy as np
from PIL import Image
import pytest

from fdw_sim.cells.inspection.bead_disposition import run_disposition
from fdw_sim.cells.inspection.bead_vision import measure, summarize, N
from scripts.replay_bead_inspection import replay
from test_bead_vision import CAL, image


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
