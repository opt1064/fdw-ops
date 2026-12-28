"""Read-only workshop-to-lift consistency checks without Isaac or USD."""
import json
import math

import pytest

from fdw_sim.visualization.pipe_dock_check import compare_dock


HEIGHT = .3539947271347046


def _observation(index):
    # Distinct deliveries may use the same vehicle. Mimic single-precision
    # world positions at the arm base, where the workshop is 24 m from zero.
    part, amr = f"PART_{index}", f"AMR_0{1 + index % 2}"
    vehicle = f"/World/FDW/AMRs/{amr}"
    root = vehicle + "_PipeCradle"
    base = [24.309999465942383, 10.100000381469727, .8500000238418579]
    center = [23.23, 10.10, HEIGHT + .4]
    return dict(
        status="MEASURED", errors=[], cell_id="WELDING_CELL_01", motion_execution="schematic",
        physical_handoff_verified=False, part_id=part, transfer_id=f"MOVE_{index:08X}", amr_id=amr,
        arm_base_world_m=base, reach_screen=dict(base_world_matrix_m=[
            [1, 0, 0, base[0]], [0, 1, 0, base[1]], [0, 0, 1, base[2]], [0, 0, 0, 1]]),
        payload_center_world_m=center,
        payload=dict(shape="Cylinder", path=f"/World/FDW/Parts/{part}", axis_local="Y",
                     axis_world=[0, 1, 0], length_m=.525, transverse_diameters_m=[.105, .105],
                     half_height_world_m=.0525, dynamic_rigid_body=False, collision_enabled=False),
        amr_deck=dict(
            source="mir100", height_m=HEIGHT, top_world_z_m=HEIGHT, physical_contact_verified=False,
            paths=[f"{vehicle}_USD/Geometry/base_footprint/{s}/{s}"
                   for s in ("mir_100_base", "mir_100_base_1")],
            centered_radius_m=.22200711071491241, flat_area_m2=[.33386, .33792], payload_bottom_gap_m=.3475),
        pipe_cradle=dict(
            root_path=root, physical=False, world_y_alignment_assumed=True, meters_per_unit=1,
            seat_world_m=center.copy(), center_parent_m=center.copy(), cradle_center_error_m=0,
            axis="Y", axis_world=[0, 1, 0], pipe_radius_m=.0525, pipe_length_m=.525,
            base_size_m=[.18, .398, .018], height_m=.4, deck_support_margin_m=.003601524705762915,
            saddle_offsets_y_m=[-.18, .18], rail_size_m=[.085, .05, .02], saddle_tilt_deg=45,
            footprint_m=[.18, .41], center_opening_m=.31, collider_paths=[],
            support_paths=[f"{root}/{s}" for s in ("FrontLeft", "FrontRight", "RearLeft", "RearRight")]))


def _rows():
    return [_observation(i) for i in range(3)]


def test_three_distinct_deliveries_match_without_authorizing_physical_handoff():
    rows = _rows()
    before = json.dumps(rows)
    result = compare_dock(rows, HEIGHT + 1e-8)
    assert result["status"] == "MATCHED" and result["observations"] == 3
    assert result["part_ids"] == ["PART_0", "PART_1", "PART_2"]
    assert result["max_center_error_m"] == pytest.approx(1e-8)
    assert result["max_deck_error_m"] == pytest.approx(1e-8)
    assert 0 < result["max_base_error_m"] < 1e-6
    assert result["physical_handoff_verified"] is False
    json.dumps(result, allow_nan=False)
    assert json.dumps(rows) == before


@pytest.mark.parametrize("height", [None, False, "0.354", math.inf, math.nan, -.354, 10**400, HEIGHT + .001])
def test_requires_matching_live_deck_height(height):
    with pytest.raises(ValueError):
        compare_dock(_rows(), height)


def test_requires_three_complete_records():
    rows = _rows()
    for incomplete in (None, {}, rows[:-1], rows + [rows[0]], [rows[0], None, rows[2]]):
        with pytest.raises(ValueError):
            compare_dock(incomplete, HEIGHT)
    del rows[0]["pipe_cradle"]["axis_world"]
    with pytest.raises(ValueError, match="axis_world"):
        compare_dock(rows, HEIGHT)


@pytest.mark.parametrize("field,bad", [
    ("status", "PARTIAL"), ("errors", ["missing robot"]), ("physical_handoff_verified", 0),
    ("cell_id", "WELDING_CELL_02"), ("amr_id", "AMR_02"), ("transfer_id", "MOVE_00000001"),
    ("motion_execution", "verified"), ("part_id", "PART_0"), ("payload.path", "/World/FDW/Parts/PART_1"),
    ("payload.shape", "Cube"), ("payload.axis_world", [1, 0, 0]), ("payload.axis_local", "X"),
    ("payload.length_m", math.nan), ("payload.transverse_diameters_m", [.105, .104]),
    ("payload.half_height_world_m", ".0525"), ("payload_center_world_m", [25.1, 8.7, .754]),
    ("arm_base_world_m", [24.3, 10.1, .85]), ("reach_screen.base_world_matrix_m", []),
    ("reach_screen.base_world_matrix_m.3.3", 0), ("reach_screen.base_world_matrix_m.1.3", 10.10001),
    ("reach_screen.base_world_matrix_m.0.1", .002), ("reach_screen.base_world_matrix_m.0.0", True),
    ("reach_screen.base_world_matrix_m.1.1", 1.00005),
    ("amr_deck.height_m", .35), ("amr_deck.top_world_z_m", .37), ("amr_deck.source", "placeholder"),
    ("amr_deck.paths.1", "unrelated"), ("amr_deck.centered_radius_m", .21),
    ("amr_deck.payload_bottom_gap_m", .001), ("amr_deck.flat_area_m2.1", -1.),
    ("pipe_cradle.physical", True), ("pipe_cradle.root_path", "/Other"), ("pipe_cradle.height_m", .5),
    ("pipe_cradle.saddle_offsets_y_m", [.18, .18]), ("pipe_cradle.axis_world", [0, -1, 0]),
    ("pipe_cradle.seat_world_m.1", 0.), ("pipe_cradle.support_paths.0", "missing"),
    ("pipe_cradle.deck_support_margin_m", -.01), ("pipe_cradle.cradle_center_error_m", math.inf),
])
def test_bad_last_observation_cannot_be_hidden_by_two_good_deliveries(field, bad):
    rows = _rows()
    obj = rows[-1]
    *parents, key = [int(s) if s.isnumeric() else s for s in field.split(".")]
    for step in parents:
        obj = obj[step]
    obj[key] = bad
    with pytest.raises(ValueError):
        compare_dock(rows, HEIGHT)


def test_copying_a_previous_payload_under_a_new_transfer_is_rejected():
    rows = _rows()
    rows[-1]["part_id"] = rows[0]["part_id"]
    rows[-1]["payload"]["path"] = rows[0]["payload"]["path"]
    with pytest.raises(ValueError, match="duplicate part_id"):
        compare_dock(rows, HEIGHT)
