"""Projection of the original finite parallel lot onto an all-at-once order."""
import copy
import csv
from types import SimpleNamespace

import pytest

from fdw_sim.visualization import auto_metrics as m, multi_supply, parallel_fleet, parallel_line
from fdw_sim.visualization.inspection_route import InspectionRoute


@pytest.fixture
def reference():
    feed = multi_supply.SupplyRoute
    fleet = SimpleNamespace(enter_end_sec=68.9, feeds=[feed(), feed(), parallel_fleet.StagedSupply()])
    decisions = {("TUBE_01", 1): "REWORK", ("TUBE_02", 1): "PASS",
                 ("TUBE_03", 1): "FAIL", ("TUBE_01", 2): "PASS"}
    return dict(dt_sec=1/120, sequence=parallel_line.plan(fleet, InspectionRoute()), decisions=decisions)


@pytest.mark.parametrize("n", range(10, 21))
def test_repeat_reference_horizon_queues_and_service(reference, n):
    original = copy.deepcopy(reference)
    rows, orders = m.repeat_parallel(reference, n)
    report = m.compare(reference, rows, orders, n)
    assert reference == original
    stats = report["baseline"]
    full, tail = divmod(n, 3)
    assert stats["completed"] == n and stats["passed"] == n-full
    assert stats["duration_s"] == pytest.approx(1167.4*full+[0, 781.4, 980.4][tail])
    assert stats["inspections"] == n+(n+2)//3
    assert stats["resources"]["camera"]["busy_s"] == stats["inspections"]*30
    assert stats["resources"]["arc"]["busy_s"] == stats["inspections"]*20
    assert stats["resources"]["B"]["blocked_details_s"]["staged"] == full*68.5
    assert stats["waits"]["infeed"]["total_s"] == full*68.5
    assert stats["waits"]["rework"]["total_s"] == full*374+[0, 0, 187][tail]
    assert stats["waits"]["raw"]["total_s"] == pytest.approx(
        sum(i//3*1167.4+[0, 182, 298.1][i % 3] for i in range(n)))
    assert report["gains"]["duration_saved_s"] == 0
    if not tail:
        for name, resource in stats["resources"].items():
            for key in ("occupancy_pct", "utilization_pct"):
                assert resource[key] == pytest.approx(report["original"]["resources"][name][key])


def test_comparison_rejects_different_missions_and_duration_swaps(reference):
    rows, orders = m.repeat_parallel(reference, 12)
    bad = dict(orders)
    bad["TUBE_12", 1] = "PASS"
    with pytest.raises(ValueError, match="different batch"):
        m.compare(reference, rows, bad, 12)
    arc = next(s for s in rows if s["phase"] == "WELD")
    arc["end"] -= 1
    with pytest.raises(ValueError, match="different arc"):
        m.compare(reference, rows, orders, 12)
    for n in (9, 21, 12.0):
        with pytest.raises(ValueError):
            m.repeat_parallel(reference, n)
    reference["dt_sec"] = 1/60
    with pytest.raises(ValueError):
        m.repeat_parallel(reference, 12)


def test_csv_reports_signed_differences(reference, tmp_path):
    rows, orders = m.repeat_parallel(reference, 12)
    delayed = [dict(s, begin=s["begin"]+120, end=s["end"]+120) for s in rows]
    report = m.compare(reference, delayed, orders, 12)
    dest = tmp_path / "results.csv"
    m.write_csv(dest, report)
    assert dest.read_bytes().startswith(b"\xef\xbb\xbf")
    with dest.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.reader(stream))
    assert all(len(row) == 7 for row in table)
    lookup = {(row[0], row[1]): row[-1] for row in table}
    assert float(lookup["생산", "총 소요 시간"]) == 1
    assert float(lookup["투입 전", "평균 대기"]) == 1
    assert float(lookup["검사 로봇", "점유율"]) < 0
    assert float(lookup["생산", "양품 생산량"]) < 0
