"""Verify rack selection from synchronized images before arming pipe motion."""
from copy import deepcopy
import json

import pytest
from PIL import Image

from fdw_sim.cells.inspection.bead_disposition import run_disposition
from fdw_sim.cells.inspection.bead_vision import GAP_SCALE_MM, N, STEP_DEG, measure, summarize
from fdw_sim.cells.inspection.sort_release import load_orders
from test_bead_vision import CAL, image


def _capture(folder, gap_sizes):
    path = folder/"bead_inspection_test.json"
    strips = path.with_suffix(".frames")/"strips"
    strips.mkdir(parents=True)
    offset = [.00015, -.00019, .00008]
    camera = dict(CAL, axis_angle_deg=61.)
    scans, specs = [], []
    for i, size in enumerate(gap_sizes):
        rows = []
        for j in range(N):
            rgb = image(j, width=0 if j < size else 21)
            row = measure(rgb, camera)
            serial = i*N + j
            y = row["sample_y_px"]
            Image.fromarray(rgb[y-3:y+4]).save(strips/f"{serial:05d}.png")
            rows.append(dict(row, command_deg=j*STEP_DEG, retries=int(j > 0), image_index=serial))
        scans.append(dict(part_id=f"PIPE_{10-i}", observations=rows, closure_sector=0,
                          duplicate_exposures_discarded=N, **summarize(rows)))
        specs.append(dict(radius_m=.0525, wall_m=.003, length_m=.525, center_m=offset.copy(),
                          pipe_axis=[-1., 0., 0.], synthetic_gap_deg=size*STEP_DEG,
                          synthetic_gap_center_deg=(61.-(size-1)*STEP_DEG/2) if size else None))
    report = dict(status="PASSED_SIMULATED_BEAD_INSPECTION", errors=[], scans=scans, camera=camera,
                  specimens=specs, measured_offset_m=offset, optical_inspection_verified=True,
                  physical_shipment_verified=False, capture=dict(images=dict(strips=3*N)),
                  gap_scale_mm=GAP_SCALE_MM, disposition=run_disposition(scans))
    path.write_text(json.dumps(report), encoding="utf-8")
    return path, report


@pytest.fixture(scope="module")
def three_parts(tmp_path_factory):
    return _capture(tmp_path_factory.mktemp("optical"), (17, 0, 6))


def test_routing_uses_replayed_measurement_not_part_number_or_index(three_parts):
    path, report = three_parts
    path.write_text(json.dumps(report), encoding="utf-8")
    orders = load_orders(path)
    assert [(o["part_id"], o["verdict"], o["rack"]) for o in orders] == [
        ("PIPE_10", "FAIL", "REJECT"), ("PIPE_9", "PASS", "SHIPPING"), ("PIPE_8", "REWORK", "REWELD")]
    assert [o["gap_mm"] for o in orders] == pytest.approx([31.1541, 0, 10.99557], abs=.0001)
    assert orders[1]["synthetic_gap_center_deg"] is None
    assert orders[2]["measured_offset_m"] == report["measured_offset_m"]
    assert orders[2]["score"] == pytest.approx(.72511, abs=.00001)


@pytest.mark.parametrize("field,value", [
    (("status",), "FAILED"),
    (("errors",), ["camera stopped"]),
    (("optical_inspection_verified",), False),
    (("physical_shipment_verified",), True),
    (("measured_offset_m",), [.002, .002, .002]),
    (("measured_offset_m", 0), float("nan")),
    (("capture", "images", "strips"), 539),
    (("scans", 0, "closure_sector"), 1),
    (("scans", 2, "valid"), False),
    (("scans", 1, "observations", 70, "command_deg"), 142.),
    (("scans", 2, "observations", 51, "retries"), 4),
    (("scans", 1, "observations", 0, "width_px"), 20),
    (("scans", 2, "duplicate_exposures_discarded"), 0),
    (("specimens", 1, "length_m"), .625),
    (("specimens", 2, "synthetic_gap_center_deg"), 150.),
    (("specimens", 0, "synthetic_gap_deg"), 0.),
    (("disposition", "results", 0, "verdict"), "PASS"),
    (("disposition", "results", 2, "release_eligible"), True),
    (("disposition", "quarantine_events", 0, "reason"), "REWORK"),
    (("disposition", "results", 0, "part_id"), "PIPE_9"),
])
def test_bad_evidence_aborts_entire_batch(three_parts, field, value):
    path, original = three_parts
    report = deepcopy(original)
    parent = report
    for key in field[:-1]:
        parent = parent[key]
    parent[field[-1]] = value
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        load_orders(path)


def test_missing_strip_blocks_all_pickups(tmp_path, three_parts):
    _, report = three_parts
    path = tmp_path/"bead_inspection_missing.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="00000.png"):
        load_orders(path)


def test_duplicate_rack_claims_are_blocked_even_when_measurements_replay(tmp_path):
    path, _ = _capture(tmp_path, (0, 0, 6))
    with pytest.raises(ValueError, match="single-place rack"):
        load_orders(path)
