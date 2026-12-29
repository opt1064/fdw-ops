"""Per-batch time accounting on the common 120 Hz simulation clock.

Intervals are half-open. Work is a commanded operation, including an empty
drive or robot return. Reservations such as handoffs, holding still during
clamping and explicit staging are reported separately. Neither GPU rendering
time nor instantaneous motor power is a utilization signal.

All stock is available at tick zero. Queue time belongs to the next service,
including gaps within a service and the explicit staged wait for a free dock.
Required motions, tool changes, contact checks and settling are service time.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping
import math


HZ = 120
_STAGES = ("raw", "infeed", "weld", "outbound", "inspection", "scan", "sorting", "rework")
_HOLD = {"SETTLE_ON_SUPPORT", "HOLD_ABOVE_JIG", "REST_ON_JIG"}
_INBOUND = {"SUPPLY_TRANSPORT", "FINAL_APPROACH"}
_EMPTY = {"BACK_EMPTY", "BACK_STOCK", "ENTER_STOCK", "BYPASS_STOCK"}


def serial_segments(report, scan_sec=30.):
    """Insert equivalent scan service into a completed, paused-sensor serial log."""
    if (report["status"] != "PASSED_SIMULATED_MULTI_LINE" or report["errors"]
            or report["dt_sec"] != 1/HZ or not 0 < scan_sec < math.inf
            or not math.isclose(scan_sec*HZ, round(scan_sec*HZ), rel_tol=0., abs_tol=1e-8)):
        raise ValueError("expected completed 120 Hz serial run and integer scan ticks")
    cursor = delay = 0
    segments = []
    for s in report["sequence"]:
        n, begin, end = s["cycle"], s["begin"], s["end"]
        if (type(n) is not int or not 1 <= n <= len(report["cycles"]) or begin != cursor
                or end < begin or type(begin) is not int or type(end) is not int):
            raise ValueError("inconsistent serial clock")
        cycle = report["cycles"][n-1]
        if cycle["part_id"] != s["part_id"]:
            raise ValueError("serial part mismatch")
        scan = s["group"] == "VISION"
        if scan != (end == begin) or (scan and s["phase"] != "RGB_SCAN"):
            raise ValueError("expected zero-time serial camera phase")
        start = begin+delay
        if scan:
            delay += round(scan_sec*HZ)
        carrier = "A" if s["group"] in ("SUPPLY", "LOAD", "DELIVER", "RELOAD", "BACK") else None
        segments.append(dict(part_id=s["part_id"], attempt=cycle["attempt"], group=s["group"],
                             phase=s["phase"], begin=start, end=end+delay, carrier=carrier))
        cursor = end
    if cursor != report["physics"]["completed_physics_steps"] or not cursor:
        raise ValueError("incomplete serial run")
    return segments


def _orders(decisions):
    if isinstance(decisions, Mapping):
        results = dict(decisions)
    else:
        results = {}
        for row in decisions:
            key = (row["part_id"], row["attempt"])
            order = row["decision"]
            if (key in results or order.get("part_id", key[0]) != key[0]
                    or order.get("valid", True) is not True):
                raise ValueError("invalid or repeated inspection")
            results[key] = order["verdict"]
    if any(v not in ("REWORK", "PASS", "FAIL") for v in results.values()):
        raise ValueError("unknown inspection verdict")
    return results


def _tasks(s):
    """Return stage and resource reservations (name, operation, busy)."""
    g, p, amr = s["group"], s["phase"], s["carrier"]
    if g in ("SUPPLY", "LOAD", "DELIVER", "BACK", "RELOAD") and amr not in ("A", "B"):
        raise ValueError(f"missing carrier for {g}/{p}")
    weld, inspect = "weld_robot", "inspection_robot"
    if g == "INDEX":
        return "infeed", [("feeder", "index", True)]
    if g == "SUPPLY":
        if p.startswith("INFEED_"):
            return "infeed", [("feeder", "infeed", p != "INFEED_SETTLE"), (amr, "handoff", False)]
        if p not in _INBOUND | {"STAGED", "SUPPLY_DOCK"}:
            raise ValueError(f"unknown supply activity {p}")
        return "infeed", [(amr, "loaded" if p in _INBOUND else p.lower(), p in _INBOUND)]
    if g == "LOAD":
        return "weld", [(weld, "loading", p not in _HOLD), (amr, "handoff", False)]
    if g in ("COUPLE", "RETURN", "RELEASE"):
        if p in ("CLAMP_CLOSE", "CLAMP_HOLD", "UNCLAMP", "VERIFY_TORCH"):
            return "weld", [(weld, "fixture_or_check", False)]
        return "weld", [(weld, "tool_change", True)]
    if g == "TRACE":
        tasks = [(weld, "trace", p not in ("PREFLOW", "POSTFLOW"))]
        if p == "WELD":
            tasks.append(("arc", "arc_on", True))
        return "weld", tasks
    if g == "DELIVER":
        if p == "TRANSPORT":
            return "outbound", [(amr, "loaded", True)]
        if p.startswith(("UNLOAD_", "INSPECT_")) or p == "TO_INSPECTION":
            return "inspection", [(inspect, "unload", True), (amr, "handoff", False)]
        return "outbound", [(weld, "dispatch", True), (amr, "handoff", False)]
    if g == "CLEAR":
        return "inspection", [(inspect, "wrist_clear", True)]
    if g == "VISION" and p == "RGB_SCAN":
        return "scan", [("camera", "scan", True), (inspect, "scan_clearance", False)]
    if g == "SORT":
        return "sorting", [(inspect, "sorting", p not in _HOLD)]
    if g == "RESET":
        return "rework" if p == "SEEK_REWELD" else None, [(inspect, "return", True)]
    if g == "RELOAD":
        return "rework", [(inspect, "rework_pickup", True), (amr, "handoff", False)]
    if g == "BACK":
        if p in _EMPTY:
            return None, [(amr, "empty", True)]
        if p == "BACK_LOADED":
            return "rework", [(amr, "loaded", True)]
    raise ValueError(f"unknown operation {g}/{p}")


def _usage(reservations, horizon):
    usage = {}
    for name, entries in sorted(reservations.items()):
        cursor = 0
        work, held = Counter(), Counter()
        for begin, end, activity, active in sorted(entries):
            if begin < cursor:
                raise ValueError(f"double booking of {name} at step {begin}")
            cursor = end
            counts = work if active else held
            counts[activity] += end-begin
        busy, blocked = sum(work.values()), sum(held.values())
        occupied = busy+blocked
        usage[name] = dict(busy_s=busy/HZ, blocked_s=blocked/HZ, idle_s=(horizon-occupied)/HZ,
                           occupied_s=occupied/HZ, utilization_pct=100*busy/horizon,
                           occupancy_pct=100*occupied/horizon,
                           details_s={k: v/HZ for k, v in work.items()},
                           blocked_details_s={k: v/HZ for k, v in held.items()})
    return usage


def _split_staged(segments):
    """Recover the hold when the runner logged the composite drive as one segment."""
    from .parallel_fleet import StagedSupply

    route = StagedSupply()
    for s in segments:
        a, b = s["begin"], s["end"]
        if (s["group"] == "SUPPLY" and s["phase"] == "SUPPLY_TRANSPORT"
                and s["part_id"] == "TUBE_03" and s["carrier"] == "B"
                and b-a == round(route.duration*HZ)):
            lo = a+round(route.hold_start*HZ)
            hi = a+round(route.hold_end*HZ)
            yield dict(s, end=lo)
            yield dict(s, phase="STAGED", begin=lo, end=hi)
            yield dict(s, phase="FINAL_APPROACH", begin=hi)
        else:
            yield s


def _translation(segments, windows):
    """Intersect the triple windows with straight, non-turning drive legs."""
    from .parallel_fleet import StagedSupply

    result = []
    for s in segments:
        if (s["part_id"] != "TUBE_03" or s["group"] != "SUPPLY" or s["phase"] not in _INBOUND):
            continue
        route = StagedSupply()
        t = s["begin"]
        legs = route.legs[-1:] if s["phase"] == "FINAL_APPROACH" else route.legs[:-1]
        for leg in legs:
            end = t+round(leg.duration*HZ)
            if leg.end[:2] != leg.start[:2]:
                for window in windows:
                    lo, hi = max(t, window["begin"]), min(end, window["end"], s["end"])
                    if lo < hi:
                        result.append(dict(begin=lo, end=hi))
            t = end
    return result


def _overlap(segments):
    """Only the requested first inspection, second arc and third loaded drive."""
    def find(part, group, phases):
        return [(s["begin"], s["end"]) for s in segments
                if s["part_id"] == part and s["attempt"] == 1
                and s["group"] == group and s["phase"] in phases]

    windows = []
    for a in find("TUBE_01", "VISION", {"RGB_SCAN"}):
        for b in find("TUBE_02", "TRACE", {"WELD"}):
            for c in find("TUBE_03", "SUPPLY", _INBOUND):
                lo, hi = max(a[0], b[0], c[0]), min(a[1], b[1], c[1])
                if lo < hi:
                    windows.append(dict(begin=lo, end=hi))
    return windows


def _flow(flow, orders):
    """Reconstruct one queue per next service, with zeroes retained in the means."""
    passes, parts, waits, gaps = [], [], defaultdict(list), []
    for part in sorted({p for p, n in flow}):
        attempts = sorted(n for p, n in flow if p == part)
        if attempts not in ([1], [1, 2]):
            raise ValueError("missing, repeated or unsupported repair")
        cursor = 0
        for n in attempts:
            rows = flow[part, n]
            verdict = orders[part, n]
            if (verdict == "REWORK") != (n < attempts[-1]):
                raise ValueError("missing repair or unjustified second pass")
            stages = list(_STAGES if n == 1 else _STAGES[2:])
            if verdict != "REWORK":
                stages.remove("rework")
            pending = dict.fromkeys(stages, 0)
            done = {}
            origin = cursor
            for stage, s in rows:
                a, b = s["begin"], s["end"]
                if stage not in pending:
                    raise ValueError(f"unexpected {stage} for {part} pass {n}")
                if a < cursor:
                    raise ValueError(f"overlapping operations on {part}")
                if a > cursor or s["phase"] == "STAGED":
                    cause = "raw" if not done and n == 1 else stage
                    until = b if s["phase"] == "STAGED" else a
                    pending[cause] += until-cursor
                    gaps.append(dict(part_id=part, attempt=n, stage=cause, begin=cursor, end=until,
                                     next_phase=s["phase"]))
                done[stage] = b
                cursor = b
            required = [k for k in stages if k != "raw"]
            observed = [stage for i, (stage, s) in enumerate(rows) if not i or stage != rows[i-1][0]]
            if (required != observed or sum(s["phase"] == "WELD" for _, s in rows) != 1
                    or sum(s["phase"] == "RGB_SCAN" for _, s in rows) != 1
                    or rows[-1][1]["phase"] != ("BACK_LOADED" if verdict == "REWORK" else "RETRACT_OPEN")):
                raise ValueError(f"incomplete process for {part} pass {n}")
            for stage, delay in pending.items():
                waits[stage].append(delay)
            passes.append(dict(part_id=part, attempt=n, verdict=verdict,
                               begin=rows[0][1]["begin"], end=cursor, sorted_at_s=done["sorting"]/HZ,
                               service_s=(cursor-origin-sum(pending.values()))/HZ,
                               wait_s={k: v/HZ for k, v in pending.items()}))
        start = flow[part, 1][0][1]["begin"]
        parts.append(dict(part_id=part, attempts=len(attempts), verdict=orders[part, attempts[-1]],
                          released_s=0., first_service_s=start/HZ, lead_s=cursor/HZ,
                          after_start_s=(cursor-start)/HZ))
    summary = {}
    for k in _STAGES:
        q = waits[k]
        summary[k] = dict(total_s=sum(q)/HZ, count=len(q), mean_s=sum(q)/len(q)/HZ if q else 0.,
                          max_s=max(q, default=0)/HZ)
    return passes, parts, summary, gaps


def analyze(segments, decisions):
    """Calculate finite-lot rates and resource allocations from completed events."""
    orders = _orders(decisions)
    flow, booked = defaultdict(list), defaultdict(list)
    segments = list(segments)
    if not segments or not orders:
        raise ValueError("no completed passes")
    for s in segments:
        if (type(s["begin"]) is not int or type(s["end"]) is not int or not 0 <= s["begin"] < s["end"]
                or type(s["attempt"]) is not int or not isinstance(s["part_id"], str)
                or not s["part_id"]):
            raise ValueError("invalid interval or pass")
    segments = sorted(_split_staged(segments), key=lambda s: s["begin"])
    horizon = max(s["end"] for s in segments)
    for s in segments:
        stage, tasks = _tasks(s)
        if stage:
            flow[s["part_id"], s["attempt"]].append((stage, s))
        for name, activity, active in tasks:
            booked[name].append((s["begin"], s["end"], activity, active))
    if flow.keys() != orders.keys():
        raise ValueError("unmatched passes and verdicts")
    resources = _usage(booked, horizon)
    passes, parts, waits, gaps = _flow(flow, orders)
    windows = _overlap(segments)
    straight = _translation(segments, windows)
    total = len(parts)
    passed = sum(p["verdict"] == "PASS" for p in parts)
    first = sum(orders[p["part_id"], 1] == "PASS" for p in parts)
    lead = sum(p["lead_s"] for p in parts)
    return dict(steps=horizon, duration_s=horizon/HZ, completed=total, passed=passed, failed=total-passed,
                inspections=len(orders), reworks=len(orders)-total, mean_lead_s=lead/total,
                throughput_per_hour=total*3600*HZ/horizon, good_per_hour=passed*3600*HZ/horizon,
                first_pass_yield=first/total, final_yield=passed/total,
                resources=resources, waits=waits, queue_intervals=gaps, parts=parts, passes=passes,
                triple_translation_windows=straight,
                triple_translation_s=sum(w["end"]-w["begin"] for w in straight)/HZ,
                triple_windows=windows, triple_overlap_s=sum(w["end"]-w["begin"] for w in windows)/HZ)


def compare(serial, parallel):
    """Positive deltas denote savings or rate gains for the same batch."""
    def signature(stats):
        return sorted((r["part_id"], r["attempt"], r["verdict"]) for r in stats["passes"])

    if (signature(serial) != signature(parallel) or
            serial["resources"]["camera"]["busy_s"] != parallel["resources"]["camera"]["busy_s"]):
        raise ValueError("different batch, outcomes or inspection service time")
    saved = serial["duration_s"]-parallel["duration_s"]
    return dict(duration_saved_s=saved, duration_reduction_pct=100*saved/serial["duration_s"],
                throughput_gain_pct=100*(parallel["throughput_per_hour"]/serial["throughput_per_hour"]-1),
                good_per_hour_gain_pct=(100*(parallel["good_per_hour"]/serial["good_per_hour"]-1)
                                        if serial["good_per_hour"] else None),
                mean_lead_saved_s=serial["mean_lead_s"]-parallel["mean_lead_s"],
                wait_saved_s={k: serial["waits"][k]["total_s"]-parallel["waits"][k]["total_s"]
                              for k in _STAGES})
