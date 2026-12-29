"""Schedule a fixed three-pipe challenge on two independent carriers and arms."""
from .multi_line import GAPS, processing
from .multi_motion import RELOAD_DURATIONS, RESET_DURATIONS
from .parallel_fleet import ENTER_SEC, EMPTY_RETURNS, SUPPLY_STARTS
from .parallel_return import SEEK_SEC
from .parallel_vision import SCAN_SEC
from .multi_supply import INDEX_SEC


HZ = 120
PARTS = list(GAPS)
JOBS = (0, 1, 2, 0)


def receiver(group, phase):
    return (group in ("CLEAR", "VISION", "SORT", "RESET", "RELOAD")
            or phase.startswith(("UNLOAD_", "INSPECT_")) or phase == "TO_INSPECTION")


def vacant(s):
    return s["group"] == "BACK" and s["phase"] != "BACK_LOADED"


def plan(fleet, route):
    """Reserve machine slots. Every transfer still requires live contact evidence.

    The held repair slot is conditional on the first optical order. A missed
    challenge case blocks the reserved reload instead of forcing a verdict.
    """
    result = []

    def add(n, at, group, phase, seconds, carrier=None):
        end = at+round(seconds*HZ)
        result.append(dict(cycle=n, part_id=PARTS[JOBS[n-1]], attempt=2 if n == 4 else 1,
                           group=group, phase=phase, begin=at, end=end, carrier=carrier))
        return end

    add(2, round(ENTER_SEC*HZ), "BACK", "ENTER_STOCK", fleet.enter_end_sec-ENTER_SEC, "B")
    for n, item in enumerate(JOBS, 1):
        repair = n == 4
        inbound = "B" if item else "A"
        if not repair:
            at = round((SUPPLY_STARTS[item]-(INDEX_SEC if item else 0))*HZ)
        moves = processing(fleet.feeds[item], route, item, 2 if repair else 1, INDEX_SEC)
        for group, phase, seconds in moves:
            carrier = inbound if group in ("LOAD", "SUPPLY") else "A" if group == "DELIVER" else None
            at = add(n, at, group, phase, SCAN_SEC if group == "VISION" else seconds, carrier)
            if inbound == "B" and group == "LOAD" and phase == "RETRACT_OPEN":
                if at != round(EMPTY_RETURNS[item-1]*HZ):
                    raise ValueError("dock release out of sync with B")
                add(n, at, "BACK", "BACK_STOCK", fleet.feeds[0].duration, "B")
            if n < 3 and phase == "INSPECT_CLEAR":
                add(n, at, "BACK", "BACK_EMPTY", route.duration, "A")
        if n < 3:
            for p, duration in RESET_DURATIONS.items():
                at = add(n, at, "RESET", p, duration)
        if n == 3:
            at = add(1, at, "RESET", "SEEK_REWELD", SEEK_SEC)
            for p, duration in RELOAD_DURATIONS.items():
                at = add(1, at, "RELOAD", p, duration, "A")
            at = add(1, at, "BACK", "BACK_LOADED", route.duration, "A")
    return sorted(result, key=lambda s: s["begin"])


def drive_a(active, tick, current, feed, route):
    for s in active:
        if s["carrier"] != "A":
            continue
        phase = s["phase"]
        u = (tick-s["begin"])/(s["end"]-s["begin"])
        if s["group"] == "SUPPLY":
            return feed.sample(phase, u)
        if phase == "TRANSPORT":
            return route.sample(u*route.duration)
        if phase in ("BACK_EMPTY", "BACK_LOADED"):
            return route.sample((1.-u)*route.duration)
    return current


def validate_results(cycles, occupancy):
    expected = ["REWORK", "PASS", "FAIL", "PASS"]
    if len(cycles) != 4 or len(occupancy) != 3 or set(occupancy.values()) != set(PARTS) or "REWELD" in occupancy:
        raise ValueError("incomplete batch")
    for i, c in enumerate(cycles):
        part = PARTS[JOBS[i]]
        scan, order = c["scan"], c["decision"]
        if (c["part_id"] != part or scan["part_id"] != part or order["part_id"] != part
                or c["pipe_path"] != scan["pipe_path"] or c["pipe_path"] != c["welding"]["pipe_path"]
                or c["attempt"] != (2 if i == 3 else 1) or order["verdict"] != expected[i]
                or abs(scan["gap_deg"]-(0. if i == 3 else GAPS[part])) > 2.
                or (i and occupancy.get(c["slot"]) != part)):
            raise ValueError("inconsistent part, destination or optical control")
        if i < 3 and c["supply"]["status"] != "PASSED_SIMULATED_SUPPLY":
            raise ValueError("supply incomplete")
    if not cycles[0]["rework_pickup"] or not cycles[3]["welding"]["retained_original_bead"]:
        raise ValueError("missing rework custody")
