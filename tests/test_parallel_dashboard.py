"""Self-contained report rendering and input protection checks."""
import base64
import json
import os

import pytest

from scripts import parallel_dashboard as dashboard
from test_inspection_route import survey
from test_parallel_metrics import _serial
from test_replay_parallel_line import _report, fleet


@pytest.fixture
def reports(tmp_path, fleet):
    report = _report(fleet)
    report.update(status="PASSED_SIMULATED_PARALLEL_LINE", errors=[])
    for c in report["cycles"]:
        c["decision"]["score"] = .875
        c["scan"]["coverage_deg"] = 360.
    run, base = tmp_path/"parallel.json", tmp_path/"serial.json"
    run.write_text(json.dumps(report), encoding="utf-8")
    base.write_text(json.dumps(_serial()), encoding="utf-8")
    return run, base


@pytest.mark.parametrize("kind,header", [
    ("mp4", b"\x00\x00\x00\x10ftypisom\x00\x00\x02\x00"),
    ("webm", b"\x1a\x45\xdf\xa3\x9f\x42\x82\x84webm"),
])
def test_standalone_timeline_with_optional_media(reports, tmp_path, kind, header):
    run, base = reports
    out = tmp_path/"reports"/"batch.html"
    dashboard.generate(run, base, out)
    html = out.read_text(encoding="utf-8")
    assert 'src="' not in html
    assert "__PAYLOAD__" not in html and "__MEDIA__" not in html
    data = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert data["parallel"]["triple_translation_s"] == 8.
    assert data["serial"]["duration_s"] == 1733.4
    assert data["diff"]["duration_saved_s"] == 566.
    assert {k[2] for k in data["bars"]["TUBE_03"]} >= {"turn", "drive", "wait"}
    assert "파이프 병렬 생산 분석" in html
    still, video = tmp_path/"still.jpg", tmp_path/f"movie.{kind}"
    still.write_bytes(b"\xff\xd8\xfftest\xff\xd9")
    video.write_bytes(header)
    dashboard.generate(run, base, out, still=still, video=video)
    html = out.read_text(encoding="utf-8")
    for mime, path in (("image/jpeg", still), (f"video/{kind}", video)):
        source = f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode("ascii")
        assert f'src="{source}"' in html
    assert "http:" not in html and "https:" not in html
    video.write_bytes(b"not an mp4")
    with pytest.raises(ValueError, match="MP4"):
        dashboard.generate(run, base, out, video=video)
    assert out.read_text(encoding="utf-8") == html


def test_input_validation_and_alias_protection(reports, tmp_path):
    run, base = reports
    out = tmp_path/"batch.html"
    for k in ("status", "steps", "summary"):
        corrupt = json.loads(run.read_text(encoding="utf-8"))
        if k == "status":
            corrupt[k] = "PASSED_SIMULATED_MULTI_LINE"
        elif k == "steps":
            corrupt["physics"]["completed_physics_steps"] -= 1
        else:
            corrupt["summary"]["passed"] += 1
        bad = tmp_path/"incomplete.json"
        bad.write_text(json.dumps(corrupt), encoding="utf-8")
        with pytest.raises(ValueError):
            dashboard.generate(bad, base, out)
        assert not out.exists()
    for path in (run, base, out):
        with pytest.raises(ValueError, match="overwrite"):
            dashboard.generate(run, base, path, video=out)
    os.link(base, out)
    with pytest.raises(ValueError, match="overwrite"):
        dashboard.generate(run, base, out)
