"""Timing and optical inputs for scheduling experiments.

Run python -m fdw_sim.visualization.auto_reference REPORT.json OUTPUT.json
to extract this small fixture from a completed parallel run. This validates
the report's timing and recorded optical observations. Independent replay
of the original RGB files and physics traces is in replay_parallel_line.py.
"""

import argparse
import hashlib
import json
from pathlib import Path

from ..cells.inspection.bead_vision import summarize
from . import parallel_line, parallel_metrics, production_line
from .inspection_route import InspectionRoute
from .parallel_fleet import Fleet
from .parallel_vision import SAMPLE_TICKS, SCAN_TICKS


DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config" / "auto_reference.json"


def inspection(profile_index, attempt, part_id, reference):
    """At scan completion replay one measured width per optical sector.

    The recorded decisions are for baseline accounting only. No simulated
    dispatch or optical decision needs the injected synthetic gap size.
    """
    if (type(profile_index) is not int or not 0 <= profile_index < len(parallel_line.PARTS)
            or type(attempt) is not int or attempt not in (1, 2)):
        raise ValueError("invalid inspection profile or attempt")
    source = parallel_line.PARTS[profile_index]
    matches = [s for s in reference["scans"] if s["part_id"] == source and s["attempt"] == attempt]
    if len(matches) != 1:
        raise ValueError("missing or repeated optical profile")
    scan, = matches
    scale = scan["mm_by_width_px"]
    if any(type(w) is not int or str(w) not in scale for w in scan["width_px"]):
        raise ValueError("missing optical calibration")
    rows = [dict(sector=i, width_px=w, apparent_width_mm=scale[str(w)], gap=w < 10)
            for i, w in enumerate(scan["width_px"])]
    replay = dict(part_id=part_id, observations=rows, closure_sector=scan["closure_sector"], **summarize(rows))
    return production_line.decision(replay, part_id)


def _validate(ref):
    if (ref["dt_sec"] != 1/parallel_metrics.HZ or ref["synthetic_gaps_deg"] != parallel_line.GAPS
            or ref["sequence"] != parallel_line.plan(Fleet(ref["survey"]), InspectionRoute())
            or len(ref["scans"]) != len(parallel_line.JOBS) or len(ref["decisions"]) != len(ref["scans"])):
        raise ValueError("incompatible parallel reference")
    for index, row in zip(parallel_line.JOBS, ref["decisions"]):
        part = parallel_line.PARTS[index]
        if row["part_id"] != part or row["decision"] != inspection(index, row["attempt"], part, ref):
            raise ValueError("replayed widths and recorded decision disagree")
    stats = parallel_metrics.analyze(ref["sequence"], ref["decisions"])
    if stats["steps"] != ref["steps"]:
        raise ValueError("incomplete reference clock")
    return stats


def load_reference(path=None):
    """Load a compact fixture and cross-check pass identities and service intervals."""
    ref = json.loads(Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
    _validate(ref)
    return ref


def extract(path):
    """Keep all scheduled phases and losslessly reduce the measured width data."""
    path = Path(path)
    data = path.read_bytes()
    r = json.loads(data)
    if r["status"] != "PASSED_SIMULATED_PARALLEL_LINE" or r["errors"]:
        raise ValueError("parallel run did not complete")
    parallel_line.validate_results(r["cycles"], r["occupancy"])
    plan = r["sequence"]
    steps = max(s["end"] for s in plan)
    physics = r["physics"]
    if (physics["completed_physics_steps"] != steps
            or physics["physics_step_backend"] != "direct_physx_simulate_fetch"
            or physics["manual_step_failed"] is not False
            or physics["explicit_physics_time_sec"] != steps*r["dt_sec"]):
        raise ValueError("inconsistent timing in parallel report")
    ref = dict(source=path.name, sha256=hashlib.sha256(data).hexdigest(), steps=steps,
               dt_sec=r["dt_sec"], synthetic_gaps_deg=r["synthetic_gaps_deg"],
               survey=r["survey"], sequence=plan, decisions=[], scans=[])
    for phase in plan:
        if phase["group"] != "VISION":
            continue
        cycle = r["cycles"][phase["cycle"]-1]
        scan, part = cycle["scan"], phase["part_id"]
        if (phase["end"] != cycle["scan_step"] or phase["end"]-phase["begin"] != SCAN_TICKS
                or scan["sample_ticks"] != list(SAMPLE_TICKS)
                or production_line.decision(scan, part) != cycle["decision"]):
            raise ValueError("inconsistent scan timing or disposition")
        obs = scan["observations"]
        widths = {str(o["width_px"]): o["apparent_width_mm"] for o in obs}
        if any(widths[str(o["width_px"])] != o["apparent_width_mm"] for o in obs):
            raise ValueError("nonuniform optical scale within a scan")
        identity = dict(part_id=part, attempt=cycle["attempt"])
        ref["decisions"].append(dict(**identity, decision=cycle["decision"]))
        ref["scans"].append(dict(**identity, closure_sector=scan["closure_sector"],
                                 width_px=[o["width_px"] for o in obs], mm_by_width_px=widths))
    if _validate(ref) != r["summary"]:
        raise ValueError("parallel summary differs from recorded work")
    return ref


def _compact(data, indent=""):
    """Keep one phase, scan or obstacle per line for readable fixture diffs."""
    if isinstance(data, dict):
        items = [json.dumps(k)+": "+_compact(v, indent+"  ") for k, v in data.items()]
        start, end = "{", "}"
    elif isinstance(data, list):
        items = [json.dumps(v, separators=(",", ":"), allow_nan=False) for v in data]
        start, end = "[", "]"
    else:
        return json.dumps(data, allow_nan=False)
    return start+"\n"+indent+"  "+(",\n"+indent+"  ").join(items)+"\n"+indent+end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = extract(args.report)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(_compact(payload)+"\n")
