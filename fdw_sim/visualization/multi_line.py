"""Custody and dispatch for a three-pipe batch in one live physics session."""
import gzip
import json
import math

from .production_line import check_rest, sequence

# Defects are mesh inputs. Only an optical decision may request a repair.
GAPS = {"TUBE_01": 11, "TUBE_02": 0, "TUBE_03": 36}


def processing(feed, route, index, attempt, index_sec):
    if attempt not in (1, 2) or not 0 <= index < len(GAPS):
        raise ValueError("invalid pass")
    plan = sequence(feed, route)
    if attempt == 2:
        return [p for p in plan if p[0] != "SUPPLY"]
    return ([("INDEX", "INDEX_BANK", index_sec)] if index else []) + plan


def slot_for(order, part, occupied):
    if (order.get("part_id") != part or order.get("valid") is not True
            or part in occupied.values() or order["release_eligible"] != (order["verdict"] == "PASS")):
        raise ValueError("unavailable part or invalid optical release")
    name = {"PASS": "SHIPPING", "FAIL": "REJECT", "REWORK": "REWELD"}[order["verdict"]]
    if order["rack"] != name:
        raise ValueError("inconsistent destination")
    if name == "SHIPPING" and name in occupied:
        name = "SHIPPING2"
    if name in occupied:
        raise ValueError("no free output slot")
    return name


def check_parked(center, axis, pads, loads, seat):
    check_rest(dict(center_m=center, pads_n=pads, rack=loads), seat, "rack")
    if not abs(axis[0]) > math.cos(math.radians(2)):
        raise ValueError("misaligned output")


def back_loaded(row):
    """Both saddles must retain the same released part for the complete reverse route."""
    seat, yaw = row["cradle_m"], row["yaw_rad"]
    delta = math.dist(row["center_m"], seat)
    loads = row["cradle_n"]
    if not (delta < .005 and min(sum(loads[:2]), sum(loads[2:])) > .01
            and math.dist(row["axis"], [-math.sin(yaw), math.cos(yaw), 0.]) < math.radians(2.)
            and max(row["pads_n"]+row["infeed_n"]+row["source_n"]+row["target_n"]+
                    row["clamp_n"]+[sum(r) for r in row["rack_n"].values()]+[row["other_n"]]) <= .01):
        raise ValueError("lost or obstructed load on return trip")
    return delta


def record(directory, report, segment, data):
    """Checkpoint each completed phase independently to bound peak trace memory."""
    if len(data) != segment["end"] - segment["begin"]:
        raise ValueError("missing physics steps")
    if data:
        path = directory / f"{len(report['sequence']):04d}.jsonl.gz"
        with gzip.open(path, "xt", compresslevel=1, encoding="utf8") as stream:
            for row in data:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
    report["sequence"].append(segment)


def finish(report, steps):
    occupied = report["occupancy"]
    if (set(occupied.values()) != set(GAPS) or len(occupied) != len(GAPS)
            or "REWELD" in occupied):
        raise ValueError("unfinished or duplicate output")
    cursor = 0
    for s in report["sequence"]:
        if s["begin"] != cursor or s["end"] < cursor:
            raise ValueError("discontinuous simulation")
        cursor = s["end"]
    if steps != cursor:
        raise ValueError("unreported steps")
    # Acceptance criteria for this challenge batch, never passed to the dispatcher.
    events = [(c["part_id"], c["attempt"], c["decision"]["verdict"]) for c in report["cycles"]]
    if events != [("TUBE_01", 1, "REWORK"), ("TUBE_01", 2, "PASS"),
                  ("TUBE_02", 1, "PASS"), ("TUBE_03", 1, "FAIL")]:
        raise ValueError("optical controls did not produce the expected challenge cases")
    if not report["cycles"][0].get("rework_pickup") or not report["cycles"][1]["welding"]["repair"]:
        raise ValueError("missing repair evidence")
    for c in report["cycles"]:
        if c["decision"]["verdict"] != "REWORK" and occupied.get(c["slot"]) != c["part_id"]:
            raise ValueError("occupancy mismatch")
        if c["attempt"] == 1 and c["supply"]["status"] != "PASSED_SIMULATED_SUPPLY":
            raise ValueError("incomplete supply")
        if not abs(c["scan"]["gap_deg"]-c["welding"]["synthetic_gap_deg"]) <= 2:
            raise ValueError("optical control mismatch")
    return dict(steps=steps, duration_s=steps*report["dt_sec"], pipes=len(occupied),
                inspections=len(events), reworks=sum(c["attempt"] == 2 for c in report["cycles"]),
                pass_count=sum(k.startswith("SHIPPING") for k in occupied),
                fail_count=int("REJECT" in occupied))
