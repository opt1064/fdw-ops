"""Image evidence tests. The measurement path has no specimen or expected-verdict parameter."""
import math

import numpy as np
import pytest

from fdw_sim.cells.inspection.bead_vision import decode_index, measure, summarize
from fdw_sim.cells.inspection.bead_disposition import run_disposition


CAL = dict(size_px=[960, 540], center_camera_m=[0., 0., -.933], focal_px=2978.)


def image(sector=0, width=22):
    a = np.zeros((540, 960, 3), np.uint8)
    a[180:360, :, :] = [28, 85, 104]
    a[180:360, 480-width//2:480-width//2+width] = [195, 115, 45]
    for j, bit in enumerate([1, 0]+[(sector >> k) & 1 for k in range(8)]):
        x = round(479.5+(47+7*(j+.5))*2.978/(.933-.05285))
        a[266:274, x-9:x+10, :] = 185 if bit else 13
    return a


def test_optical_sector_and_gap():
    for idx in (0, 1, 7, 74, 129, 179):
        for width in (22, 11, 7, 0):
            r = measure(image(idx, width), CAL)
            assert r["sector"] == idx and r["width_px"] == width
            assert r["gap"] == (width < 10)


@pytest.mark.parametrize("failure", ["missing", "ambiguous", "code", "occluded", "shadow",
                                     "bad_shape", "float", "misaligned", "bad_distance"])
def test_unreadable_frame_never_counts_as_visible_bead(failure):
    a = image()
    cam = dict(CAL)
    if failure == "missing":
        a[:, 640:] = 0
    if failure == "ambiguous":
        a[:, 690:705] = 99
    if failure == "code":
        a = image(180)
    if failure == "occluded":
        a[:, 420:447] = 240
    if failure == "shadow":
        a[:, 470:490] = 0
    if failure == "bad_shape":
        a = a[:-1]
    if failure == "float":
        a = a.astype(float)
    if failure == "misaligned":
        a = image(0, 0)
        a[:, 494:507] = [195, 115, 45]
    if failure == "bad_distance":
        cam["center_camera_m"] = [0., 0., -2.]
    with pytest.raises(ValueError):
        measure(a, cam)


def observations(broken):
    visible, gap = measure(image(), CAL), measure(image(0, 0), CAL)
    return [dict(gap if i in broken else visible, sector=i, rotation_deg=i*2.) for i in range(180)]


@pytest.mark.parametrize("broken, verdict", [(set(), "PASS"), ({178, 179, 0, 1, 2, 3}, "REWORK"),
                                               (set(range(18)), "FAIL"), (set(range(180)), "FAIL")])
def test_circular_gap_policy(broken, verdict):
    scan = summarize(observations(broken))
    assert scan["longest_gap_mm"] == pytest.approx(math.pi*105*len(broken)/180)
    assert scan["gap_mm"] == scan["longest_gap_mm"]
    result = run_disposition([dict(scan, part_id="unknown")])
    assert result["results"][0]["verdict"] == verdict


def test_missing_repeated_and_reordered_frames_fail_closed():
    rows = observations(set())
    for corrupt in (rows[:-1], rows+[rows[-1]], rows[::-1], [rows[1]]+rows[1:],
                    [dict(rows[0], gap=True)]+rows[1:]):
        with pytest.raises(ValueError):
            summarize(corrupt)


def test_index_depends_on_image():
    assert decode_index(image(103), CAL) != decode_index(image(13), CAL)
