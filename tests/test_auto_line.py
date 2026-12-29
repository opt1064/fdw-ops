"""Online carrier bidding, repair precedence and matched finite-lot trials."""
from collections import Counter
from copy import deepcopy

import pytest

from fdw_sim.visualization import auto_line as line
from fdw_sim.visualization.auto_reference import load_reference


@pytest.fixture(scope="module")
def reference():
    return load_reference()


def _run(ref, n=12, credit=60, balance=0):
    return line.Line(ref, n, line.Policy(credit, balance)).schedule()


@pytest.mark.parametrize("n", range(10, 21))
def test_completion_and_final_drain(reference, n):
    seq, orders, signals = _run(reference, n)
    stats = line.check_flow(seq, orders, signals, n)
    repairs = (n+2)//3
    assert stats["completed"] == n
    assert stats["reworks"] == repairs
    assert stats["inspections"] == n+repairs
    assert stats["failed"] == n//3
    assert stats["passed"] == n-n//3
    assert Counter(s["kind"] for s in signals) == {
        "raw": n, "delivery": n+repairs, "repair": repairs,
    }
    assert [s["part_id"] for s in signals if s["kind"] == "raw"] == [
        f"TUBE_{i:02d}" for i in range(1, n+1)
    ]
    assert orders[-1]["decision"]["verdict"] != "REWORK"
    if n % 3 == 1:
        assert orders[-1]["part_id"] == f"TUBE_{n:02d}"
        assert orders[-1]["attempt"] == 2
    assert stats["steps"] == max(s["end"] for s in seq if s["group"] == "SORT")


@pytest.mark.parametrize("n", [9, 21, 12.0, True])
def test_only_supported_lots(reference, n):
    with pytest.raises(ValueError):
        _run(reference, n)


def test_selected_policy_is_feasible_and_reproducible(reference):
    result = line.optimize(12, reference)
    trials = result["trials"]
    assert len(trials) == 9
    assert all(t["min_distance_m"] >= result["fleet"]["min_center_distance_required_m"]
               for t in trials)
    best = min(trials, key=lambda t: (t["duration_s"], t["rework_wait_s"], t["mean_lead_s"]))
    assert result["selected"] == best["policy"]
    assert best["duration_s"] == result["comparison"]["dynamic"]["duration_s"] == 3385.3
    assert result["comparison"]["baseline"]["duration_s"] == 4*1167.4
    rows = line.Line(reference, 12, line.Policy(**result["selected"])).schedule()
    assert rows == (result["sequence"], result["decisions"], result["dispatches"])
    assert result["new_physics_verified"] is result["fresh_rgb"] is False


def test_no_decision_before_observation(reference):
    seq, orders, signals = _run(reference)
    # Substituting a clean scan must change the choice precisely at the
    # first scan boundary, even though the stored reference verdict is unchanged.
    altered = deepcopy(reference)
    altered["scans"][0]["width_px"] = [23]*180
    seq2, orders2, signals2 = _run(altered)
    tick = orders[0]["tick"]
    assert [s for s in signals if s["tick"] < tick] == [s for s in signals2 if s["tick"] < tick]
    assert [s for s in seq if s["begin"] < tick] == [s for s in seq2 if s["begin"] < tick]
    assert orders2[0]["tick"] == tick
    assert orders2[0]["decision"]["verdict"] == "PASS"
    assert next(s["kind"] for s in signals if s["tick"] == tick) == "repair"
    assert next(s["kind"] for s in signals2 if s["tick"] == tick) == "raw"
    assert all(s["kind"] != "repair" for s in signals2)


@pytest.mark.parametrize("penalty,expected", [(0, "B"), (25, "A")])
def test_bid_accounts_for_delivery_and_load_balance(reference, penalty, expected):
    rows, orders, signals = _run(reference, credit=0, balance=penalty)
    feed = next(s for s in signals if s["kind"] == "raw" and s["part_id"] == "TUBE_03")
    bids = feed["bids"]
    assert {b["carrier"] for b in bids} == {"A", "B"}
    winner = min(bids, key=lambda b: (b["cost_s"], b["load_s"]))
    assert winner["carrier"] == feed["carrier"] == expected
    outbound = next(s for s in signals if s["kind"] == "delivery" and s["part_id"] == "TUBE_02")
    assert outbound["carrier"] == winner["outbound"] == line.other(expected)
    load = next(s for s in rows if s["group"] == "LOAD" and s["part_id"] == "TUBE_03")
    assert load["begin"] == line.ticks(winner["load_s"])
    assert line.check_flow(rows, orders, signals, 12)["reworks"] == 4


def test_pending_repair_ages_without_starvation(reference):
    rows, orders, signals = _run(reference, credit=0)
    deferred = next(s for s in signals if s.get("deferred"))
    assert deferred["tick"] == orders[0]["tick"]
    assert deferred["kind"] == "raw" and deferred["deferred"] == "TUBE_01"
    repair = next(s for s in signals if s["kind"] == "repair")
    assert repair["part_id"] == deferred["deferred"]
    assert repair["tick"] == orders[1]["tick"]
    released = max(s["end"] for s in rows if s["group"] == "SORT"
                   and s["part_id"] == repair["part_id"] and s["attempt"] == 1)
    assert (repair["tick"]-released)/line.HZ == repair["age_s"] == repair["credit_s"]
    assert 0 < repair["slot_loss_s"] <= repair["credit_s"]


@pytest.mark.parametrize("failure", ["missing", "duplicate", "wrong_kind", "late_raw",
                                    "wrong_carrier", "too_early", "late_scan"])
def test_corrupt_dispatch_rejected(reference, failure):
    rows, orders, signals = _run(reference)
    if failure == "missing":
        signals.pop()
    elif failure == "duplicate":
        signals[-1] = signals[0]
    elif failure == "wrong_kind":
        signals[0]["kind"] = "unknown"
    elif failure == "late_raw":
        signals[0]["tick"] = 1
    elif failure == "wrong_carrier":
        signals[1]["carrier"] = line.other(signals[1]["carrier"])
    elif failure == "too_early":
        repair = next(s for s in signals if s["kind"] == "repair")
        repair["tick"] = orders[0]["tick"]-1
    elif failure == "late_scan":
        orders[0]["tick"] += 1
    with pytest.raises(ValueError):
        line.check_flow(rows, orders, signals, 12)


@pytest.mark.parametrize("group,phase", [("SUPPLY", "SUPPLY_TRANSPORT"), ("LOAD", "SETTLE_ON_SUPPORT"),
                                         ("DELIVER", "INSPECT_LOWER"), ("RELOAD", "AMR_CLEAR")])
def test_change_of_carrier_without_overlapping_reservations(reference, group, phase):
    rows, orders, signals = _run(reference)
    bad = next(s for s in rows if s["group"] == group and s["phase"] == phase)
    bad["carrier"] = line.other(bad["carrier"])
    # These examples fit the free carrier's calendar but break the part handoff.
    assert line.parallel_metrics.analyze(rows, orders)["completed"] == 12
    with pytest.raises(ValueError):
        line.check_flow(rows, orders, signals, 12)
