"""Exercise the Bash review supervisor with a fake Isaac launcher."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[1]/"scripts/run_pipe_review.sh"
MOCK = r'''
set -euo pipefail
# Some Windows Git distributions supply Bash as sh.exe without tee.
if ! command -v tee >/dev/null; then
    tee() {
        while IFS= read -r line; do
            printf '%s\n' "$line" >>"$1"
            printf '%s\n' "$line"
        done
    }
fi
mock_isaac() {
    echo "$*" >>calls
    case "$1" in
        scripts/run_poc1_level2_2.py)
            echo '[VALIDATION] PASSED logical disposition scenario'
            echo '[HANDOFF] 3 dock observations saved: geometry.json'
            echo '[]' >geometry.json ;;
        scripts/run_pipe_lift.py)
            local scenario=LIFT report="${@: -1}/pipe_transfer_x.json"
            if [[ " $* " == *" --transfer "* ]]; then scenario=TRANSFER; fi
            if [[ "$FAULT" == stale ]]; then report="pipe_transfer_old.json"; fi
            if [[ "$FAULT" != empty ]]; then echo '{}' >"$report"; fi
            if [[ "$FAULT" != missing ]]; then echo "[PIPE] saved: $report"; fi
            if [[ "$FAULT" == duplicate ]]; then echo "[PIPE] saved: $report"; fi
            if [[ "$FAULT" != failed ]]; then echo "[PIPE] PASSED_SIMULATED_PIPE_${scenario} []"; fi
            if [[ "$FAULT" == exit ]]; then return 7; fi ;;
        scripts/run_tool_change.py)
            if [[ "$FAULT" == bad_change ]]; then echo '[CHANGE] FAILED []'; return 0; fi
            local change_report="${@: -1}/tool_change_x.json"
            if [[ "$FAULT" == old_change ]]; then change_report=tool_change_stale.json; fi
            echo '{}' >"$change_report"
            echo "[CHANGE] saved: $change_report"
            if [[ "$FAULT" == dup_change ]]; then echo "[CHANGE] saved: $change_report"; fi
            echo '[CHANGE] PASSED_SIMULATED_TOOL_CHANGE []'
            if [[ "$FAULT" == late_exit ]]; then return 9; fi ;;
        scripts/run_weld_trace.py)
            if [[ "$FAULT" == bad_trace ]]; then echo '[WELD] FAILED []'; return 0; fi
            local weld_report="${@: -1}/weld_trace_x.json"
            if [[ "$FAULT" == old_weld ]]; then weld_report=weld_trace_stale.json; fi
            echo '{}' >"$weld_report"
            echo "[WELD] saved: $weld_report"
            if [[ "$FAULT" == dup_weld ]]; then echo "[WELD] saved: $weld_report"; fi
            echo '[WELD] PASSED_SIMULATED_WELD_TRACE []'
            if [[ "$FAULT" == trace_exit ]]; then return 7; fi ;;
        -m)
            if [[ "$FAULT" != survey ]]; then echo '{}' >"$3"; fi ;;
        scripts/run_inspection_transfer.py)
            if [[ "$FAULT" == inspect_failed ]]; then echo '[INSPECT] FAILED []'; return 0; fi
            local transfer_report="${@: -1}/inspection_transfer_x.json"
            if [[ "$FAULT" == old_transfer ]]; then transfer_report=inspection_transfer_old.json; fi
            echo '{}' >"$transfer_report"
            echo "[INSPECT] saved: $transfer_report"
            if [[ "$FAULT" == dup_transfer ]]; then echo "[INSPECT] saved: $transfer_report"; fi
            echo '[INSPECT] PASSED_SIMULATED_INSPECTION_TRANSFER []'
            if [[ "$FAULT" == inspect_exit ]]; then return 8; fi ;;
        scripts/run_bead_inspection.py)
            if [[ "$FAULT" == bead_failed ]]; then echo '[BEAD] FAILED []'; return 0; fi
            local bead_report="${@: -1}/bead_inspection_x.json"
            if [[ "$FAULT" == old_bead ]]; then bead_report=bead_inspection_old.json; fi
            if [[ "$FAULT" == wrong_bead ]]; then bead_report="${@: -1}/inspection_transfer_x.json"; fi
            if [[ "$FAULT" != missing_bead ]]; then echo '{}' >"$bead_report"; fi
            echo "[BEAD] saved: $bead_report"
            if [[ "$FAULT" == dup_bead ]]; then echo "[BEAD] saved: $bead_report"; fi
            echo '[BEAD] PASSED_SIMULATED_BEAD_INSPECTION []'
            if [[ "$FAULT" == bead_exit ]]; then return 9; fi ;;
        scripts/run_sort_transfer.py)
            if [[ "$FAULT" == sort_failed ]]; then echo '[SORT] FAILED []'; return 0; fi
            local sort_report="${@: -1}/sort_transfer_x.json"
            if [[ "$FAULT" == old_sort ]]; then sort_report=sort_transfer_old.json; fi
            if [[ "$FAULT" == wrong_sort ]]; then sort_report="${@: -1}/bead_inspection_x.json"; fi
            if [[ "$FAULT" != missing_sort ]]; then echo '{}' >"$sort_report"; fi
            if [[ "$FAULT" == empty_sort ]]; then : >"$sort_report"; fi
            echo "[SORT] saved: $sort_report"
            if [[ "$FAULT" == dup_sort ]]; then echo "[SORT] saved: $sort_report"; fi
            echo '[SORT] PASSED_SIMULATED_SORT_TRANSFER []'
            if [[ "$FAULT" == sort_exit ]]; then return 10; fi ;;
        *) return 99 ;;
    esac
}
ISAACSIM_PYTHON_EXE=mock_isaac
source scripts/run_pipe_review.sh "$@"
'''


def run(tmp_path, args, fault=""):
    shell = shutil.which("bash")
    if not shell and os.name == "nt" and shutil.which("git"):
        candidate = Path(shutil.which("git")).parents[1]/"usr/bin/sh.exe"
        if candidate.is_file():
            shell = str(candidate)
    if not shell:
        pytest.skip("review runner needs Bash")
    (tmp_path/"scripts").mkdir()
    (tmp_path/"scripts/run_pipe_review.sh").write_bytes(SCRIPT.read_bytes().replace(b"\r\n", b"\n"))
    env = dict(os.environ, FAULT=fault, PATH=str(Path(shell).parent)+os.pathsep+os.environ["PATH"])
    proc = subprocess.run([shell, "-s", "--", *args], input=MOCK, env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=20)
    calls = tmp_path/"calls"
    return proc, calls.read_text().splitlines() if calls.exists() else []


@pytest.mark.parametrize("args", [[], ["--transfer"], ["--tool-change"],
                                  ["--headless", "--tool-change"], ["--tool-change", "--transfer", "--capture"]])
def test_change_is_opt_in_and_requires_transfer(tmp_path, args):
    p, calls = run(tmp_path, args)
    assert p.returncode == 0, p
    change = "--tool-change" in args
    assert len(calls) == 2+change
    assert ("--transfer" in calls[1].split()) == ("--transfer" in args or change)
    if change:
        assert calls[2].startswith("scripts/run_tool_change.py ")
        out = calls[1].split()[-1]
        assert calls[2].endswith(f"--transfer-report {out}/pipe_transfer_x.json --output-dir {out}")
        for mode in ("--headless", "--capture"):
            assert (mode in calls[2].split()) == (mode in args)
        assert "[PIPE REVIEW] Clamping and tool change passed." in p.stdout


@pytest.mark.parametrize("fault", ["missing", "duplicate", "empty", "stale", "failed",
                                   "exit", "bad_change", "late_exit"])
def test_no_false_tool_change_success(tmp_path, fault):
    p, calls = run(tmp_path, ["--tool-change"], fault)
    assert p.returncode != 0
    assert len(calls) == (3 if fault in ("bad_change", "late_exit") else 2)
    if fault in ("exit", "late_exit"):
        assert p.returncode == (7 if fault == "exit" else 9)
    assert "Clamping and tool change passed." not in p.stdout


@pytest.mark.parametrize("mode", [[], ["--headless"], ["--capture"]])
def test_weld_trace_uses_same_run_only(tmp_path, mode):
    p, calls = run(tmp_path, ["--weld-trace", *mode])
    assert p.returncode == 0 and len(calls) == 4, p
    out = calls[1].split()[-1]
    assert "--transfer" in calls[1].split()
    assert calls[3].split() == ["scripts/run_weld_trace.py", *mode, "--change-report",
                                out+"/tool_change_x.json", "--output-dir", out]


@pytest.mark.parametrize("fault", ["bad_change", "old_change", "dup_change", "bad_trace", "trace_exit"])
def test_weld_trace_rejects_missing_evidence(tmp_path, fault):
    p, calls = run(tmp_path, ["--weld-trace"], fault)
    assert p.returncode != 0 and "Circumferential tracking passed" not in p.stdout
    assert len(calls) == (4 if fault in ("bad_trace", "trace_exit") else 3)


@pytest.mark.parametrize("mode", [[], ["--headless"], ["--capture"]])
def test_inspection_uses_same_weld_and_survey(tmp_path, mode):
    p, calls = run(tmp_path, ["--inspection-transfer", *mode])
    assert p.returncode == 0 and len(calls) == 6, p
    out = calls[1].split()[-1]
    assert calls[4].split() == ["-m", "fdw_sim.visualization.inspection_route", out+"/survey.json"]
    assert calls[5].split() == ["scripts/run_inspection_transfer.py", *mode, "--weld-report",
                                out+"/weld_trace_x.json", "--survey", out+"/survey.json", "--output-dir", out]


@pytest.mark.parametrize("fault", ["bad_trace", "old_weld", "dup_weld", "survey", "inspect_failed", "inspect_exit"])
def test_inspection_rejects_stale_and_partial_runs(tmp_path, fault):
    p, calls = run(tmp_path, ["--inspection-transfer"], fault)
    assert p.returncode != 0 and "Inspection transfer passed" not in p.stdout
    assert len(calls) == (6 if fault.startswith("inspect") else 5 if fault == "survey" else 4)


@pytest.mark.parametrize("mode", [[], ["--headless"], ["--capture"]])
def test_bead_inspection_hands_off_current_weld_and_transfer_reports(tmp_path, mode):
    p, calls = run(tmp_path, ["--bead-inspection", *mode])
    assert p.returncode == 0 and len(calls) == 7, p
    out = calls[1].split()[-1]
    assert calls[6].split() == ["scripts/run_bead_inspection.py", *mode, "--weld-report",
                                out+"/weld_trace_x.json", "--transfer-report",
                                out+"/inspection_transfer_x.json", "--output-dir", out]
    assert f"Bead inspection passed. See {out}/bead_inspection_x.json" in p.stdout


@pytest.mark.parametrize("fault,expected_calls", [
    ("old_weld", 4), ("inspect_failed", 6), ("old_transfer", 6), ("dup_transfer", 6),
    ("bead_failed", 7), ("bead_exit", 7), ("old_bead", 7), ("wrong_bead", 7),
    ("dup_bead", 7), ("missing_bead", 7),
])
def test_bead_inspection_rejects_stale_and_partial_runs(tmp_path, fault, expected_calls):
    p, calls = run(tmp_path, ["--bead-inspection"], fault)
    assert p.returncode != 0 and "Bead inspection passed" not in p.stdout
    assert len(calls) == expected_calls


@pytest.mark.parametrize("mode", [[], ["--headless"], ["--capture"]])
def test_sort_transfer_uses_current_bead_inspection(tmp_path, mode):
    p, calls = run(tmp_path, ["--sort-transfer", *mode])
    assert p.returncode == 0 and len(calls) == 8, p
    out = calls[1].split()[-1]
    assert calls[6].startswith("scripts/run_bead_inspection.py ")
    assert calls[7].split() == ["scripts/run_sort_transfer.py", *mode, "--bead-report",
                               out+"/bead_inspection_x.json", "--output-dir", out]
    assert f"Sort transfer passed. See {out}/sort_transfer_x.json" in p.stdout


@pytest.mark.parametrize("fault", ["bead_failed", "bead_exit", "old_bead", "wrong_bead",
                                   "dup_bead", "missing_bead"])
def test_sort_transfer_never_starts_on_invalid_bead_report(tmp_path, fault):
    p, calls = run(tmp_path, ["--sort-transfer"], fault)
    assert p.returncode != 0 and len(calls) == 7
    assert "scripts/run_sort_transfer.py" not in " ".join(calls)


@pytest.mark.parametrize("fault", ["sort_failed", "sort_exit", "old_sort", "wrong_sort",
                                   "dup_sort", "missing_sort", "empty_sort"])
def test_sort_transfer_requires_current_successful_report(tmp_path, fault):
    p, calls = run(tmp_path, ["--sort-transfer"], fault)
    assert p.returncode != 0 and len(calls) == 8
    assert "Sort transfer passed" not in p.stdout
    if fault == "sort_exit":
        assert p.returncode == 10
