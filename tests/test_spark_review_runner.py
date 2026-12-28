"""Run the actual review supervisor against two small Python stand-ins, without Isaac."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_spark_review.sh"
SUPERVISOR = SCRIPT.read_text(encoding="utf-8").split("<<'PY'\n")[1].rsplit("\nPY", 1)[0]
FAKE = '''
import json, os, sys
from pathlib import Path
scenario = os.environ["SCENARIO"]
logdir = Path("fdw_sim/logs")
if "gripper" in __file__:
    assert "--keep-alive" not in sys.argv
    assert "--follow-amr" not in sys.argv and "--capture-amr" not in sys.argv
    assert ("--capture-transfer" in sys.argv) == (scenario in ("gui", "lost_frame"))
    assert ("--headless" in sys.argv) == (scenario not in ("gui", "lost_frame"))
    assert all(a in sys.argv for a in ("--transfer-test", "--mounted-on-fanuc", "--grasp-test"))
    if scenario == "exit":
        sys.exit(7)
    report = dict(status="PASSED_SIMULATED_GRASP_TRANSFER_PLACE", errors=[], mounted_on_fanuc=True,
                  physical_grasp_verified=True, transfer_verified=True, target_placement_verified=True,
                  empty_gripper_parked=True, returned_above_source=True)
    names = ("SETTLE_ON_SUPPORT CLOSE_CONTACT LIFT HOLD_UNSUPPORTED TRANSFER HOLD_AT_TARGET "
             "LOWER_TO_TARGET OPEN_RELEASE RETREAT_EMPTY RAISE_FOR_RETURN RETURN_ABOVE_SOURCE PARK_EMPTY")
    report["grasp_test"] = dict(report, passed_phases=12, release_verified=True,
                                phases=[dict(status="PASSED", phase=n) for n in names.split()])
    if scenario == "phase":
        report["grasp_test"]["phases"][-1]["status"] = "FAILED"
    if scenario == "release":
        report["grasp_test"]["release_verified"] = False
    if scenario == "gui":
        report["capture"] = {"complete": True}
    path = logdir / "gripper_motion_x.json"
    path.write_text(json.dumps(report))
    print("[GRIPPER MOTION] saved:", path.resolve())
else:
    assert Path(sys.argv[sys.argv.index("--transfer-report")+1]) == (logdir/"gripper_motion_x.json").resolve()
    assert "--real-robot" in sys.argv and "schematic" in sys.argv
    assert "fdw_sim/config/poc1_quality_disposition.yaml" in sys.argv
    assert ("--headless" in sys.argv) == (scenario != "gui")
    assert "--capture-transfer" not in sys.argv
    if scenario == "gui":
        assert sys.argv[sys.argv.index("--follow-amr")+1] == "AMR_01" and "--capture-amr" in sys.argv
    for key in ("--gui", "--realtime", "--keep-alive"):
        assert (key in sys.argv) == (scenario == "gui")
    rows = [dict(status="MEASURED", part_id="PART_DEMO_"+v, transfer_id=v, cell_id="WELDING_CELL_01",
                 motion_execution="schematic", physical_handoff_verified=False, errors=[])
            for v in ["PASS", "FAIL", "REWORK"]]
    if scenario == "partial":
        rows[0]["status"] = "PARTIAL"
    path = logdir / "handoff_geometry_x.json"
    path.write_text(json.dumps(rows))
    print("[HANDOFF] 3 dock observations saved:", path)
    if scenario != "missing_validation":
        print("[VALIDATION] PASSED logical disposition scenario (not physical grasp/welding)")
'''


@pytest.mark.parametrize("scenario", ["gui", "headless", "stale_transfer", "phase", "release", "exit",
                                      "stale_workshop", "missing_validation", "partial", "lost_frame"])
def test_supervisor_requires_this_runs_evidence(tmp_path, scenario):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for script in ["run_gripper_motion_test.py", "run_poc1_level2_2.py"]:
        (scripts / script).write_text(FAKE, encoding="utf-8")
    logs = tmp_path / "fdw_sim/logs"
    logs.mkdir(parents=True)
    if scenario.startswith("stale_"):
        (logs / ("gripper_motion_x.json" if scenario == "stale_transfer" else "handoff_geometry_x.json")).touch()
    args = ["--capture-transfer"] if scenario in ("gui", "lost_frame") else ["--headless"]
    if scenario == "gui":
        args += ["--follow-amr", "AMR_01", "--capture-amr"]
    result = subprocess.run([sys.executable, "-u", "-", *args], input=SUPERVISOR, text=True, cwd=tmp_path,
                            env=dict(os.environ, ISAACSIM_PYTHON_EXE=sys.executable, SCENARIO=scenario),
                            capture_output=True, timeout=15)
    assert result.returncode == (0 if scenario in ("gui", "headless") else 7 if scenario == "exit" else 1), result
    assert bool(list(logs.glob("spark_workshop*.log"))) == (scenario not in {
        "stale_transfer", "exit", "phase", "release", "lost_frame"})
    assert ("3/3 dock measurements" in result.stdout) == (result.returncode == 0)
    assert ("image sequence incomplete" in result.stdout) == (scenario == "lost_frame")


@pytest.mark.parametrize("flags", [["--capture-amr"], ["--follow-amr", "AMR_01", "--headless"]])
def test_invalid_recording_options_rejected_before_boot(tmp_path, flags):
    result = subprocess.run([sys.executable, "-u", "-", *flags], input=SUPERVISOR,
                            text=True, cwd=tmp_path, capture_output=True, timeout=10)
    assert result.returncode == 2 and "--follow-amr" in result.stderr
    assert not (tmp_path / "fdw_sim").exists()
