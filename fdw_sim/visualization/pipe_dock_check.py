"""Match passive west-dock observations to the isolated lift's reference frame."""
import math
import re

from fdw_sim.visualization.pipe_fixture import (
    BASE_SIZE_M, CRADLE_HEIGHT_M, PIPE_BASE_XYZ_M, PIPE_DOCK_XY_M,
    PIPE_LENGTH_M, PIPE_RADIUS_M, SADDLE_OFFSET_M,
)


def _number(value, name):
    # JSON booleans and numeric strings must not count as measurements.
    if type(value) not in (float, int) or (type(value) is float and not math.isfinite(value)):
        raise ValueError(f"{name}: expected a finite number")
    return value


def _match(value, expected, name, tol=1e-6):
    """Require the named fields, allowing extra diagnostics from the runner."""
    if isinstance(expected, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{name}: expected a record")
        for key, item in expected.items():
            _match(value.get(key), item, f"{name}.{key}", tol)
    elif isinstance(expected, (list, tuple)):
        if not isinstance(value, (list, tuple)) or len(value) != len(expected):
            raise ValueError(f"{name}: expected {len(expected)} values")
        for i, item in enumerate(expected):
            _match(value[i], item, f"{name}[{i}]", tol)
    elif type(expected) in (float, int):
        if abs(_number(value, name) - expected) > tol:
            raise ValueError(f"{name}: expected {expected}, got {value}")
    elif type(value) is not type(expected) or value != expected:
        raise ValueError(f"{name}: expected {expected!r}")


def _observation(row, height):
    _match(row, dict(status="MEASURED", errors=[], cell_id="WELDING_CELL_01",
                     motion_execution="schematic", physical_handoff_verified=False), "dock")
    part, amr, transfer = row["part_id"], row["amr_id"], row["transfer_id"]
    if (not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", part)
            or not re.fullmatch(r"AMR_[0-9]{2,}", amr)
            or not re.fullmatch(r"MOVE_[0-9A-F]{8}", transfer)):
        raise ValueError("invalid part, vehicle or delivery ID")
    center = (*PIPE_DOCK_XY_M, height + CRADLE_HEIGHT_M)
    _match(row["payload_center_world_m"], center, "payload_center_world_m")
    measured = row["payload_center_world_m"]
    center_error = math.dist(measured, center)
    if center_error > 1e-6:
        raise ValueError("pipe center differs from lift target")
    _match(row["payload"], dict(
        shape="Cylinder", path=f"/World/FDW/Parts/{part}", axis_local="Y", axis_world=(0, 1, 0),
        length_m=PIPE_LENGTH_M, transverse_diameters_m=[2 * PIPE_RADIUS_M] * 2,
        half_height_world_m=PIPE_RADIUS_M, dynamic_rigid_body=False, collision_enabled=False,
    ), "payload")

    # The real USD base translation can be single precision. Its matrix and
    # the separate position field must nevertheless encode the same origin.
    base = row["arm_base_world_m"]
    _match(base, PIPE_BASE_XYZ_M, "arm_base_world_m", 1e-4)
    base_error = math.dist(base, PIPE_BASE_XYZ_M)
    if base_error > 1e-4:
        raise ValueError("FANUC base exceeds the 0.1 mm position tolerance")
    frame = row["reach_screen"]["base_world_matrix_m"]
    _match(frame, [[1, 0, 0, base[0]], [0, 1, 0, base[1]], [0, 0, 1, base[2]], [0, 0, 0, 1]],
           "base_world_matrix_m", 1e-4)
    _match([r[3] for r in frame], [*base, 1], "base translation")
    _match(frame[3], [0, 0, 0, 1], "homogeneous base frame")
    for i in range(3):
        for j in range(i, 3):
            dot = sum(frame[i][k] * frame[j][k] for k in range(3))
            if abs(dot - int(i == j)) > 1e-5:
                raise ValueError("non-rigid FANUC base frame")

    vehicle = f"/World/FDW/AMRs/{amr}"
    deck = row["amr_deck"]
    _match(deck, dict(
        source="mir100", height_m=height, top_world_z_m=height, physical_contact_verified=False,
        payload_bottom_gap_m=CRADLE_HEIGHT_M - PIPE_RADIUS_M,
        paths=[f"{vehicle}_USD/Geometry/base_footprint/{mesh}/{mesh}"
               for mesh in ("mir_100_base", "mir_100_base_1")],
    ), "amr_deck")
    radius = _number(deck["centered_radius_m"], "centered_radius_m")
    margin = radius - math.hypot(*BASE_SIZE_M[:2]) / 2
    areas = deck["flat_area_m2"]
    if (margin < 0 or not isinstance(areas, list) or len(areas) != 2
            or any(_number(area, "flat_area_m2") < math.pi * radius**2 for area in areas)):
        raise ValueError("MiR100 load plane cannot support the cradle at every heading")
    root = f"{vehicle}_PipeCradle"
    cradle = row["pipe_cradle"]
    _match(cradle, dict(
        root_path=root, physical=False, world_y_alignment_assumed=True, meters_per_unit=1,
        seat_world_m=center, center_parent_m=center, cradle_center_error_m=0,
        axis="Y", axis_world=(0, 1, 0), height_m=CRADLE_HEIGHT_M,
        pipe_radius_m=PIPE_RADIUS_M, pipe_length_m=PIPE_LENGTH_M, base_size_m=BASE_SIZE_M,
        deck_support_margin_m=margin, saddle_offsets_y_m=(-SADDLE_OFFSET_M, SADDLE_OFFSET_M),
        rail_size_m=(.085, .050, .020), saddle_tilt_deg=45, footprint_m=(BASE_SIZE_M[0], 2*SADDLE_OFFSET_M + .050),
        center_opening_m=2*SADDLE_OFFSET_M - .050, collider_paths=[],
        support_paths=[f"{root}/{end}{side}" for end in ("Front", "Rear") for side in ("Left", "Right")],
    ), "pipe_cradle")
    if (math.dist(measured, cradle["seat_world_m"]) > 1e-6 or cradle["cradle_center_error_m"] < 0
            or cradle["deck_support_margin_m"] < 0):
        raise ValueError("invalid pipe seat or support margin")
    return center_error, base_error, abs(deck["height_m"] - height)


def compare_dock(rows, deck_height):
    """Validate all three workshop deliveries before running a separate lift."""
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("expected exactly three west-dock observations")
    if not .34 < _number(deck_height, "deck_height") < .37:
        raise ValueError("expected a measured MiR100 deck height")
    observations = []
    for i, row in enumerate(rows):
        try:
            observations.append(_observation(row, deck_height))
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"dock observation {i + 1}: {exc}") from exc
    for field in ("part_id", "transfer_id"):
        if len({row[field] for row in rows}) != len(rows):
            raise ValueError(f"duplicate {field} in dock observations")
    center, base, deck = map(max, zip(*observations))
    return dict(status="MATCHED", observations=len(rows), part_ids=[row["part_id"] for row in rows],
                max_center_error_m=center, max_base_error_m=base, max_deck_error_m=deck,
                physical_handoff_verified=False)
