"""Measured optical scores pass through the inspection cell and logical policy."""
import json
from unittest.mock import patch

import pytest

from fdw_sim.cells.inspection.bead_disposition import run_disposition
from fdw_sim.messaging.bus import InMemoryBus, Topics


def test_optical_results_trigger_dispatch_and_quarantine_without_shipping(monkeypatch):
    # IDs and proposed verdicts intentionally disagree with the measurements.
    scans = [dict(part_id="FAIL", valid=True, score=.85, verdict="FAIL"),
             dict(part_id="PASS", valid=True, score=.64999, verdict="PASS", reason="wide gap"),
             dict(part_id="C", valid=True, score=.65),
             dict(part_id="D", valid=True, score=.84999),
             dict(part_id="E", valid=True, score=1.)]
    sent = []
    publish = InMemoryBus.publish

    def record(bus, topic, msg):
        sent.append((topic, msg))
        publish(bus, topic, msg)

    monkeypatch.setattr(InMemoryBus, "publish", record)
    with patch("fdw_sim.cells.inspection.inspection_cell.random.gauss") as noise:
        result = run_disposition(scans)
    noise.assert_not_called()
    assert result["counts"] == {"PASS": 2, "REWORK": 2, "FAIL": 1}
    assert result["release_eligible"] == ["FAIL", "E"]
    assert result["quarantined"] == ["PASS", "C", "D"]
    assert [r["verdict"] for r in result["results"]] == ["PASS", "FAIL", "REWORK", "REWORK", "PASS"]
    assert [r["score"] for r in result["results"]] == [r["score"] for r in scans]
    assert result["results"][1]["reason"] == "wide gap"
    assert [m.part_id for t, m in sent if t == Topics.DISPATCH_COMMAND] == [r["part_id"] for r in scans]
    events = [m for t, m in sent if t == Topics.JOB_QUARANTINED]
    assert events == result["quarantine_events"]
    assert [m["reason"] for m in events] == ["FAIL", "REWORK", "REWORK"]
    assert not any(t in (Topics.JOB_COMPLETED, Topics.MATERIAL_TRANSFER) for t, _ in sent)
    assert not result["physical_shipment_verified"] and not result["automatic_rework"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("bad", [
    {}, dict(score=1), dict(valid=1, score=1), dict(valid=False, score=1, reason="occluded"),
    *(dict(valid=True, score=v) for v in [None, True, "1", -1., 1.01, float("nan"), float("inf")])
])
def test_invalid_image_or_score_is_quarantined_after_pass(bad):
    result = run_disposition([dict(part_id="A", valid=True, score=1.), dict(part_id="B", **bad)])
    row = result["results"][1]
    assert row["part_id"] == "B" and not row["valid"]
    assert row["verdict"] == "FAIL" and row["score"] == 0.
    assert row["disposition"] == "quarantined"
    assert row["disposition_reason"] == "missing_or_invalid_quality"
    assert row["reason"] == bad.get("reason", "missing_or_invalid_quality")
    assert result["release_eligible"] == ["A"]
    assert result["quarantined"] == ["B"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("scans", [[], None, [{}], [dict(part_id=" ")], [dict(part_id=1)],
                                  [dict(part_id="A"), dict(part_id="A")]])
def test_missing_or_reused_camera_identity_is_rejected(scans):
    with pytest.raises(ValueError):
        run_disposition(scans)


def test_wrong_or_missing_verdict_id_never_releases_part(monkeypatch):
    publish = InMemoryBus.publish

    def corrupt(bus, topic, msg):
        if topic == Topics.CELL_STATUS and msg.output_buffer.occupied:
            msg.verdict_part_id = "other"
        publish(bus, topic, msg)

    monkeypatch.setattr(InMemoryBus, "publish", corrupt)
    with pytest.raises(RuntimeError, match="output mismatch"):
        run_disposition([dict(part_id="A", valid=True, score=1.)])
