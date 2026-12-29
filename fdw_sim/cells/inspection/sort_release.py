"""Release one measured pipe per rack from a complete optical inspection run."""
import json
import math
from pathlib import Path

from .bead_replay import replay
from .bead_vision import GAP_SCALE_MM, N, RADIUS_MM, STEP_DEG


RACK_BY_VERDICT = {"PASS": "SHIPPING", "FAIL": "REJECT", "REWORK": "REWELD"}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_scan(scan, specimen, offset, axis_deg):
    if (specimen["center_m"] != offset or specimen["pipe_axis"] != [-1., 0., 0.]
            or specimen["radius_m"] != RADIUS_MM/1000 or specimen["length_m"] != .525
            or specimen["wall_m"] != .003):
        raise ValueError("incompatible inspection tube or fixture pose")
    rows = scan["observations"]
    if (scan["valid"] is not True or scan["closure_sector"] != 0 or len(rows) != N
            or any(row["command_deg"] != i*STEP_DEG or row["rotation_deg"] != row["command_deg"]
                   or type(row["retries"]) is not int or not 0 <= row["retries"] <= 3
                   for i, row in enumerate(rows))):
        raise ValueError("missing or unsynchronized optical coverage")
    # The closing observation at 360 degrees has no saved strip of its own.
    retries = sum(row["retries"] for row in rows)
    discarded = scan["duplicate_exposures_discarded"]
    if type(discarded) is not int or not retries <= discarded <= retries+3:
        raise ValueError("inconsistent exposure retry count")

    # Reproduce the correct visible gap on the dynamic body. Only the optical
    # measurements, never these mesh parameters, determine its destination.
    width, center = specimen["synthetic_gap_deg"], specimen["synthetic_gap_center_deg"]
    if (not _number(width) or not 0 <= width < 360 or abs(scan["gap_deg"]-width) > STEP_DEG
            or (width == 0 and center is not None)
            or (width > 0 and (not _number(center) or not 0 <= center < 360))):
        raise ValueError("inconsistent specimen appearance")
    if width:
        for row in rows:
            distance = abs(math.remainder(axis_deg - row["rotation_deg"] - center, 360.))
            if abs(distance-width/2) > STEP_DEG and row["gap"] != (distance < width/2):
                raise ValueError("specimen gap is misplaced relative to the optical scan")


def load_orders(bead_report: Path) -> list[dict]:
    """Replay all 540 measurement strips before allowing any simulated pickup.

    The three single-place racks must be empty at the start of this trial.
    Results retain scan order, regardless of part names or verdict order.
    """
    try:
        path = Path(bead_report)
        report = json.loads(path.read_text(encoding="utf-8"))
        if (report["status"] != "PASSED_SIMULATED_BEAD_INSPECTION" or report["errors"] != []
                or report["optical_inspection_verified"] is not True
                or report["physical_shipment_verified"] is not False
                or report["gap_scale_mm"] != GAP_SCALE_MM
                or report["capture"]["images"]["strips"] != 3*N
                or len(report["scans"]) != 3 or len(report["specimens"]) != 3):
            raise ValueError("expected three verified, unshipped inspection results")
        offset = report["measured_offset_m"]
        axis = report["camera"]["axis_angle_deg"]
        if (len(offset) != 3 or not all(_number(x) for x in offset)
                or math.hypot(*offset) >= .003 or not _number(axis)):
            raise ValueError("invalid measured inspection pose")
        for scan, specimen in zip(report["scans"], report["specimens"]):
            _check_scan(scan, specimen, offset, axis)

        # Replay recomputes the cell verdicts and checks the entire original
        # disposition, including part identities and both quarantine events.
        results = replay(report, path.with_suffix(".frames"), strips=True)["results"]
        if {r["verdict"] for r in results} != set(RACK_BY_VERDICT):
            raise ValueError("each single-place rack must have one destination claim")
        return [
            dict(part_id=r["part_id"], verdict=r["verdict"], rack=RACK_BY_VERDICT[r["verdict"]],
                 score=r["score"], gap_mm=s["gap_mm"], measured_offset_m=list(map(float, offset)),
                 synthetic_gap_deg=m["synthetic_gap_deg"], synthetic_gap_center_deg=m["synthetic_gap_center_deg"])
            for r, s, m in zip(results, report["scans"], report["specimens"])
        ]
    except (OSError, KeyError, TypeError, IndexError, OverflowError, RuntimeError) as exc:
        raise ValueError(f"unusable inspection evidence: {exc}") from exc
