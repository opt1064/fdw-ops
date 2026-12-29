"""Recheck a stored optical decision and every subsequent pipe contact sample."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdw_sim.cells.inspection.sort_release import load_orders
from fdw_sim.visualization.sort_evidence import SortEvidence
from fdw_sim.visualization.sort_racks import RACKS


def _same(actual, saved):
    # NumPy reductions on the Spark and x86 can differ at the last binary digit.
    # The gates themselves already ran on the unrounded data in SortEvidence.
    if isinstance(actual, dict):
        return (isinstance(saved, dict) and actual.keys() == saved.keys()
                and all(_same(v, saved[k]) for k, v in actual.items()))
    if isinstance(actual, list):
        return (isinstance(saved, list) and len(actual) == len(saved)
                and all(_same(a, b) for a, b in zip(actual, saved)))
    if isinstance(actual, float):
        return type(saved) is float and math.isclose(actual, saved, rel_tol=1e-12, abs_tol=1e-14)
    return type(actual) is type(saved) and actual == saved


def replay(report, bead_report):
    orders = load_orders(bead_report)
    if (report["status"] != "PASSED_SIMULATED_SORT_TRANSFER" or report["errors"] != []
            or report["bead_report"] != bead_report.name or report["orders"] != orders
            or report["pipe_attachment"] is not False or report["pipe_pose_writes_during_test"] is not False
            or report["physics"]["manual_step_failed"] is not False
            or report["physics"]["completed_physics_steps"] != len(report["samples"])
            or len(report["fixtures"]) != len(orders)):
        raise ValueError("incomplete or mismatched trial evidence")
    bodies = set()
    for f, order in zip(report["fixtures"], orders):
        name = order["rack"]
        target = report["racks"][name]
        if (f["mass_kg"] != .25 or f["pipe_attachment"] is not False
                or f["pipe_pose_writes_during_test"] is not False
                or list(RACKS[name]) != target["center_parent_m"]
                or f["target_support_paths"] != target["support_paths"]
                or f["target_support_path"] != "/World/SortRacks/"+name
                or f["block_path"] in bodies):
            raise ValueError("unexpected dynamic body or rack geometry")
        bodies.add(f["block_path"])
    check = SortEvidence(orders, report["dt_sec"])
    for row in report["samples"]:
        if (not 0 <= row["fk_error_m"] <= .002 or not 0 <= row["mount_error_m"] <= .002
                or len(row["q_rad"]) != 6 or not all(map(math.isfinite, row["q_rad"]))):
            raise ValueError("invalid arm feedback")
        check.update(row)
    result = check.finish()
    if any(not _same(value, report[key]) for key, value in result.items()):
        raise ValueError("recorded rack or transfer result mismatch")
    return dict(occupancy=result["occupancy"], verified_steps=result["verified_steps"],
                final_position_errors_mm={t["part_id"]: t["final_position_error_m"]*1000
                                          for t in result["transfers"]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--bead-report", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(replay(json.loads(args.report.read_text(encoding="utf8")), args.bead_report), indent=2))
