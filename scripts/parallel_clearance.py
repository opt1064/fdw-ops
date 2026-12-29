"""Audit all pairwise tube clearances from an FDW parallel run.

Run python scripts/parallel_clearance.py RUN --output clearance.json. A report file can
replace the run directory. Only numpy and the Python standard library are
required. No motion is inferred between the recorded physics ticks.
"""
import argparse
from gzip import open as gzopen
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np


PARTS = ("TUBE_01", "TUBE_02", "TUBE_03")


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def segment_distance(d, u, v, half):
    """Distance between [-half*u, half*u] and d+[-half*v, half*v].

    Evaluate all four endpoint-to-segment projections and the common
    perpendicular when both of its feet are interior to the segments.
    Parallel and point-contact cases need no special extrapolation.
    """
    du, dv, cosine = dot(d, u), dot(d, v), dot(u, v)
    best = np.full(len(d), np.inf)

    def distance2(s, t):
        r = d + np.asarray(t).reshape(-1, 1)*v - np.asarray(s).reshape(-1, 1)*u
        return dot(r, r)

    for edge in (-half, half):
        best = np.minimum(best, distance2(edge, np.clip(edge*cosine-dv, -half, half)))
        best = np.minimum(best, distance2(np.clip(du+edge*cosine, -half, half), edge))
    n = np.cross(u, v)
    denominator = dot(n, n)
    divisor = np.where(denominator > 0., denominator, 1.)
    s = dot(np.cross(d, v), n)/divisor
    t = dot(np.cross(d, u), n)/divisor
    interior = (denominator > 0.) & (np.abs(s) <= half) & (np.abs(t) <= half)
    best[interior] = np.minimum(best[interior], (dot(d, n)**2/divisor)[interior])
    return np.sqrt(best)


def bounds(d, u, v, length, radius):
    """Conservative envelope gaps in metres for equal circular tubes.

    A capsule encloses each finite cylinder. Near end-to-end pairs its
    rounded ends can overstate occupation. Also bound the flat cylinders
    using projections along each measured axis, retaining the largest
    valid lower bound at each tick. Neither result includes visual beads.
    """
    half = length/2
    capsule = segment_distance(d, u, v, half) - 2*radius
    span = half*(1.+np.abs(dot(u, v))) + radius*np.linalg.norm(np.cross(u, v), axis=1)
    projected = np.maximum(np.abs(dot(d, u)), np.abs(dot(d, v))) - span
    return capsule, np.maximum(capsule, projected)


def resolve_report(path):
    path = Path(path)
    if path.is_dir():
        files = [p for p in path.glob("*.json") if p.with_suffix(".world.gz").is_file()]
        if len(files) != 1:
            raise ValueError(f"expected one matching report and world trace in {path}, got {len(files)}")
        path = files[0]
    return path


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    physics = report["physics"]
    count, dt = physics["completed_physics_steps"], report["dt_sec"]
    if (report["status"] != "PASSED_SIMULATED_PARALLEL_LINE" or report["errors"]
            or physics["manual_step_failed"] or type(count) is not int or count < 1
            or not math.isclose(dt, 1/120, abs_tol=1e-12, rel_tol=0.)
            or not abs(physics["explicit_physics_time_sec"]-count*dt) < 1e-6):
        raise ValueError("expected a complete successful 120 Hz parallel run")
    cycles = report["cycles"]
    expected = [(p, 1) for p in PARTS] + [(PARTS[0], 2)]
    if ([(c["part_id"], c["attempt"]) for c in cycles] != expected
            or any(c["pipe_path"] != "/World/"+c["part_id"] for c in cycles)
            or cycles[0]["slot"] != "REWELD" or cycles[0]["decision"]["verdict"] != "REWORK"):
        raise ValueError("unexpected three-part identities or repair order")
    rack = report["outputs"]["REWELD"]
    length, radius = rack["pipe_length_m"], rack["pipe_radius_m"]
    if not (length > 0 and radius > 0 and math.isfinite(length+radius)):
        raise ValueError("invalid pipe dimensions")
    for shape in (report["station"], report["cradle"], report["cradle_b"]):
        if (shape["pipe_length_m"], shape["pipe_radius_m"]) != (length, radius):
            raise ValueError("inconsistent cradle and station dimensions")
    sequence = report["sequence"]
    if (not sequence or max(s["end"] for s in sequence) != count
            or any(type(s["begin"]) is not int or type(s["end"]) is not int
                   or not 0 <= s["begin"] < s["end"] <= count for s in sequence)):
        raise ValueError("inconsistent phase bounds")

    def phase(n, group, name):
        rows = [s for s in sequence if s["cycle"] == n and s["group"] == group and s["phase"] == name]
        if len(rows) != 1 or rows[0]["part_id"] != cycles[n-1]["part_id"]:
            raise ValueError(f"inconsistent phase {n} {group} {name}")
        return rows[0]

    parked = phase(1, "SORT", "RETRACT_OPEN")["end"]
    retrieval = phase(1, "RESET", "SEEK_REWELD")["begin"]
    windows = [phase(n, "DELIVER", "TO_INSPECTION") for n in (2, 3)]
    if not parked <= windows[0]["begin"] < windows[0]["end"] <= windows[1]["begin"] < windows[1]["end"] <= retrieval:
        raise ValueError("overflight outside the initial repair hold")
    return report, count, dt, length, radius, windows


def read_trace(path, count, windows, rack_center):
    # The first logged sample is tick 1. A (begin, end] command interval
    # therefore selects the Python slice [begin:end] exactly.
    xyz = np.empty((count, 3, 3))
    axes = np.empty_like(xyz)
    crossing = np.zeros(count, bool)
    for window in windows:
        crossing[window["begin"]:window["end"]] = True
    seen = 0
    with gzopen(path, "rb") as stream:
        for seen, raw in enumerate(stream, 1):
            row = json.loads(raw)
            tubes = row["tubes"]
            if (seen > count or type(row["step"]) is not int or row["step"] != seen
                    or tubes.keys() != set(PARTS)):
                raise ValueError(f"missing, extra or inconsistent tick or part at row {seen}")
            for i, part in enumerate(PARTS):
                t = tubes[part]
                if len(t["center_m"]) != 3 or len(t["axis"]) != 3:
                    raise ValueError(f"invalid tube pose at tick {seen}")
                xyz[seen-1, i] = t["center_m"]
                axes[seen-1, i] = t["axis"]
            if crossing[seen-1]:
                first = tubes[PARTS[0]]
                rails = first["support_n"]
                if (first["kind"] != "parked" or first["slot"] != "REWELD"
                        or not math.dist(first["center_m"], rack_center) < .003
                        or len(rails) != 4 or not all(0 <= v < math.inf for v in rails)
                        or min(sum(rails[:2]), sum(rails[2:])) <= .01):
                    raise ValueError(f"first pipe not supported on REWELD at tick {seen}")
    if seen != count:
        raise ValueError(f"incomplete trace, expected {count} rows and read {seen}")
    norms = np.linalg.norm(axes, axis=2)
    if not np.isfinite(xyz).all() or not np.all(np.abs(norms-1.) < .001):
        raise ValueError("invalid measured centre or nonunit axis")
    return xyz, axes/norms[:, :, None]


def analyze(path):
    path = resolve_report(path)
    report, count, dt, length, radius, windows = read_report(path)
    world = path.with_suffix(".world.gz")
    xyz, axes = read_trace(world, count, windows, report["outputs"]["REWELD"]["center_stage_m"])

    def minimum(values, i, j, begin=0, end=count):
        k = begin+int(np.argmin(values[begin:end]))
        pair = [PARTS[i], PARTS[j]]
        phases = {s["part_id"]: s["phase"] for s in report["sequence"]
                  if s["part_id"] in pair and s["begin"] <= k < s["end"] and s["group"] != "BACK"}
        return dict(gap_mm=float(1000*values[k]), step=k+1, time_s=(k+1)*dt,
                    pair=pair, active_phases=phases)

    pairs, passages = [], []
    for i, j in combinations(range(3), 2):
        capsule, flat = bounds(xyz[:, j]-xyz[:, i], axes[:, i], axes[:, j], length, radius)
        pairs.append(dict(capsule=minimum(capsule, i, j), flat_end_bound=minimum(flat, i, j)))
        if i == 0:
            window = windows[j-1]
            start, end = window["begin"], window["end"]
            passages.append(dict(moving=PARTS[j], parked=PARTS[0], slot="REWELD",
                                 begin_s=start*dt, end_s=end*dt, samples=end-start,
                                 capsule=minimum(capsule, i, j, start, end),
                                 flat_end_bound=minimum(flat, i, j, start, end)))

    def summarize(rows):
        return {key: min((r[key] for r in rows), key=lambda v: v["gap_mm"])
                for key in ("capsule", "flat_end_bound")}

    return dict(report=path.name, trace=world.name, ticks=count, dt_sec=dt,
                tube_pairs_checked=len(pairs), pair_samples=count*len(pairs),
                outer_diameter_mm=2000*radius, length_mm=1000*length,
                scope="Nominal pipe envelopes at observed physics ticks only. Excludes visual beads, "
                      "fixtures, grippers and inter-tick motion. Nonpositive bounds do not establish contact.",
                minimum=summarize(pairs), by_pair=pairs,
                over_reweld_minimum=summarize(passages), over_reweld=passages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="parallel report file or run directory")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    report = resolve_report(args.report)
    if args.output and args.output.resolve() in (report.resolve(), report.with_suffix(".world.gz").resolve()):
        parser.error("output must differ from the input files")
    result = json.dumps(analyze(report), allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(result+"\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
