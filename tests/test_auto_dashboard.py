"""Standalone production replay and incomplete-report safeguards."""
import json

import pytest

from fdw_sim.visualization.auto_metrics import repeat_parallel
from fdw_sim.visualization.auto_reference import load_reference
from fdw_sim.visualization.parallel_metrics import analyze
from scripts.auto_dashboard import render


@pytest.fixture
def report():
    rows, verdicts = repeat_parallel(load_reference(), 12)
    stats = analyze(rows, verdicts)
    decisions = [
        dict(part_id=s["part_id"], attempt=s["attempt"], tick=s["end"],
             decision=dict(verdict=verdicts[s["part_id"], s["attempt"]]))
        for s in rows if s["phase"] == "RGB_SCAN"
    ]
    return dict(n=12, sequence=rows, decisions=decisions,
                dispatches=[dict(tick=0, part_id="TUBE_01", attempt=1, carrier="A", kind="raw",
                                 reason="첫 시편 </script><script>alert(1)</script>")],
                comparison=dict(baseline=stats, dynamic=stats))


def test_inline_replay_escapes_dispatch_text(report):
    html = render(report)
    assert html.count("</script>") == 1
    assert "https:" not in html and "http:" not in html
    assert "window.seekSeconds" in html and "window.showSummary" in html
    payload = json.loads(html.split("const D=")[1].split(";\n")[0])
    assert payload["dispatches"] == report["dispatches"]
    assert payload["comparison"]["dynamic"]["completed"] == 12


def test_incomplete_report(report):
    report["decisions"][0]["tick"] -= 1
    with pytest.raises(ValueError, match="scan decisions"):
        render(report)
    report["decisions"][0]["tick"] += 1
    report["sequence"].pop()
    with pytest.raises(ValueError, match="schedule"):
        render(report)
