#!/usr/bin/env bash
# Run the mounted block experiment, then a separate logical three-job workshop.
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${ISAACSIM_PYTHON_EXE:?Set ISAACSIM_PYTHON_EXE to the Isaac Sim Python executable}"
if pgrep -f '[r]un_gripper_motion_test.py|[r]un_poc1_level2_2.py' >/dev/null; then
    echo '[SPARK REVIEW] Close the existing test viewer first.' >&2
    exit 2
fi

# The supervisor uses only the standard library. Each Isaac stage gets a fresh process.
exec python3 -u - "$@" <<'PY'
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

parser = argparse.ArgumentParser(prog="bash scripts/run_spark_review.sh", allow_abbrev=False)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--capture-transfer", action="store_true")
parser.add_argument("--follow-amr", metavar="ID")
parser.add_argument("--capture-amr", action="store_true")
args = parser.parse_args()
if args.headless and args.follow_amr:
    parser.error("--follow-amr requires a GUI")
if args.capture_amr and not args.follow_amr:
    parser.error("--capture-amr requires --follow-amr ID")
logs = Path("fdw_sim/logs").resolve()
logs.mkdir(parents=True, exist_ok=True)
stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"


def require(ok, reason):
    if not ok:
        raise SystemExit("[SPARK REVIEW] " + reason)


def run(name, command, marker, pattern, check):
    console = logs / f"spark_{name}_{stamp}.log"
    print(f"[SPARK REVIEW] {name} console: {console}")
    previous = set(logs.glob(pattern))
    report_path = None
    checked = False
    with console.open("xb") as log, subprocess.Popen(
        [os.environ["ISAACSIM_PYTHON_EXE"], *command], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1"),
    ) as process:
        for raw in process.stdout:
            log.write(raw)
            log.flush()
            sys.stdout.buffer.write(raw)
            line = raw.decode(errors="replace").strip()
            if line.startswith(marker):
                report_path = Path(line[len(marker):]).resolve()
            # Validate workshop evidence while the GUI is still open.
            if name == "workshop" and line == "[VALIDATION] PASSED logical disposition scenario (not physical grasp/welding)":
                checked = check_file(report_path, previous, pattern, check)
        code = process.wait()
    if code:
        print(f"[SPARK REVIEW] {name} failed, exit={code}. See {console}", file=sys.stderr)
        sys.exit(code if code > 0 else 128 - code)
    if name == "transfer":
        checked = check_file(report_path, previous, pattern, check)
    require(checked, f"{name}: missing or invalid evidence. See {console}")
    return report_path


def check_file(path, previous, pattern, check):
    try:
        if not path or path.parent != logs or not path.match(pattern) or path in previous or not path.is_file():
            raise ValueError(f"missing fresh {pattern} from this run")
        check(json.loads(path.read_text(encoding="utf-8")))
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"[SPARK REVIEW] Evidence unavailable or invalid: {exc}")
        return False


def transfer(report):
    grasp = report["grasp_test"]
    fields = ("physical_grasp_verified", "transfer_verified", "target_placement_verified",
              "empty_gripper_parked", "returned_above_source")
    phases = ("SETTLE_ON_SUPPORT CLOSE_CONTACT LIFT HOLD_UNSUPPORTED TRANSFER HOLD_AT_TARGET "
              "LOWER_TO_TARGET OPEN_RELEASE RETREAT_EMPTY RAISE_FOR_RETURN RETURN_ABOVE_SOURCE PARK_EMPTY").split()
    if not (all(r["status"] == "PASSED_SIMULATED_GRASP_TRANSFER_PLACE" and r["errors"] == []
                and all(r[k] is True for k in fields) for r in (report, grasp))
            and report["mounted_on_fanuc"] is True and grasp["release_verified"] is True
            and not report.get("report_incomplete") and grasp["passed_phases"] == 12
            and len(grasp["phases"]) == 12
            and [p["phase"] for p in grasp["phases"] if p["status"] == "PASSED"] == phases):
        raise ValueError("incomplete 12-phase simulated grasp/transfer/park")
    if args.capture_transfer and report.get("capture", {}).get("complete") is not True:
        raise ValueError("requested image sequence incomplete")
    print("[SPARK REVIEW] Simulated block transfer 12/12, released and parked.")


def workshop(rows):
    if not (len(rows) == 3 and {r["part_id"] for r in rows} ==
            {"PART_DEMO_PASS", "PART_DEMO_FAIL", "PART_DEMO_REWORK"}
            and len({r["transfer_id"] for r in rows}) == 3
            and all(r["status"] == "MEASURED" and r["motion_execution"] == "schematic"
                    and r["cell_id"] == "WELDING_CELL_01" and r["transfer_id"]
                    and r["physical_handoff_verified"] is False and r["errors"] == [] for r in rows)):
        raise ValueError("expected three distinct, measured schematic welding dock observations")
    print("[SPARK REVIEW] Logical disposition passed, 3/3 dock measurements. Physical workshop handoff unverified.")


transfer_flags = ["--headless"] if args.headless else []
if args.capture_transfer:
    transfer_flags.append("--capture-transfer")
transfer_report = run("transfer", ["scripts/run_gripper_motion_test.py", "--mounted-on-fanuc", "--grasp-test",
                                   "--transfer-test", "--drive-damping-scale", "10", *transfer_flags],
                      "[GRIPPER MOTION] saved: ", "gripper_motion_*.json", transfer)
display = ["--headless"] if args.headless else ["--gui", "--realtime", "--keep-alive"]
if args.follow_amr:
    display.extend(["--follow-amr", args.follow_amr])
if args.capture_amr:
    display.append("--capture-amr")
run("workshop", ["scripts/run_poc1_level2_2.py", "--config", "fdw_sim/config/poc1_quality_disposition.yaml",
                 "--transfer-report", str(transfer_report),
                 "--real-robot", "--motion-execution", "schematic", *display],
    "[HANDOFF] 3 dock observations saved: ", "handoff_geometry_*.json", workshop)
PY
