"""Scheduling experiments use complete pass timings and recorded optical inputs."""
import json

import pytest

from fdw_sim.visualization.auto_reference import inspection, load_reference
from fdw_sim.visualization.parallel_metrics import analyze


def test_reference_matches_parallel_run():
    reference = load_reference()
    stats = analyze(reference["sequence"], reference["decisions"])
    assert len(reference["sequence"]) == 317
    assert stats["steps"] == 140088
    assert stats["duration_s"] == 1167.4
    assert stats["resources"]["camera"]["busy_s"] == 120.
    assert stats["waits"]["rework"]["total_s"] == 374.


def test_only_sector_measurements_determine_new_decision():
    ref = load_reference()
    del ref["synthetic_gaps_deg"], ref["decisions"]
    for profile, attempt, verdict, expected in [(0, 1, "REWORK", .72511), (1, 1, "PASS", 1.),
                                                (2, 1, "FAIL", .17533), (0, 2, "PASS", 1.)]:
        result = inspection(profile, attempt, "TUBE_12", ref)
        assert result["part_id"] == "TUBE_12"
        assert result["verdict"] == verdict
        assert result["score"] == pytest.approx(expected, abs=.00001)
        assert result["release_eligible"] is (verdict == "PASS")
        assert all(event["part_id"] == "TUBE_12" for event in result["quarantine_events"])
    ref["scans"][0]["width_px"] = [23]*180
    assert inspection(0, 1, "TUBE_12", ref)["verdict"] == "PASS"


def test_unsupported_or_incomplete_scan_blocks_disposition():
    ref = load_reference()
    with pytest.raises(ValueError):
        inspection(2, 2, "TUBE_12", ref)
    with pytest.raises(ValueError):
        inspection(-1, 1, "TUBE_12", ref)
    ref["scans"][0]["width_px"].pop()
    with pytest.raises(ValueError):
        inspection(0, 1, "TUBE_12", ref)


def test_reject_altered_baseline(tmp_path):
    path = tmp_path / "altered.json"
    ref = load_reference()
    ref["decisions"][0]["decision"]["verdict"] = "PASS"
    path.write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ValueError, match="decision disagree"):
        load_reference(path)
    ref = load_reference()
    ref["sequence"][0]["end"] -= 1
    path.write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible"):
        load_reference(path)
