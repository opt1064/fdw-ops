#!/usr/bin/env bash
# Fresh Isaac processes for workshop, pipe motion, tool change and rotary trace.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${ISAACSIM_PYTHON_EXE:?Set ISAACSIM_PYTHON_EXE to the Isaac Sim Python executable}"
workshop=(--gui --follow-amr AMR_01)
lift=()
scenario=LIFT
change=false
trace=false
inspect=false
mode=""
for option in "$@"; do
    case "$option" in
        --transfer) scenario=TRANSFER ;;
        --tool-change) scenario=TRANSFER; change=true ;;
        --weld-trace) scenario=TRANSFER; change=true; trace=true ;;
        --inspection-transfer) scenario=TRANSFER; change=true; trace=true; inspect=true ;;
        --headless|--capture)
            if [[ -n "$mode" ]]; then echo 'Choose one display mode' >&2; exit 2; fi
            mode=$option ;;
        *) echo "Usage: bash scripts/run_pipe_review.sh [--transfer | --tool-change | --weld-trace | --inspection-transfer] [--headless | --capture]" >&2; exit 2 ;;
    esac
done
if [[ "$mode" == --headless ]]; then workshop=(--headless); lift+=(--headless); fi
if [[ "$mode" == --capture ]]; then workshop+=(--capture-amr); lift+=(--capture); fi
if [[ "$scenario" == TRANSFER ]]; then lift+=(--transfer); fi
mkdir -p fdw_sim/logs
run=$(mktemp -d fdw_sim/logs/pipe_review_XXXXXXXX)
echo "[PIPE REVIEW] $run"
"$ISAACSIM_PYTHON_EXE" scripts/run_poc1_level2_2.py "${workshop[@]}" \
    --config fdw_sim/config/poc1_quality_disposition.yaml --real-robot \
    --motion-execution schematic --pipe-handoff 2>&1 | tee "$run/workshop.log"
grep -q '^\[VALIDATION\] PASSED logical disposition scenario' "$run/workshop.log"
mapfile -t saved < <(sed -n 's/^\[HANDOFF\] 3 dock observations saved: //p' "$run/workshop.log")
if [[ ${#saved[@]} != 1 || ! -s "${saved[0]}" ]]; then
    echo '[PIPE REVIEW] Missing or ambiguous geometry report' >&2; exit 2
fi
echo '[PIPE REVIEW] Starting separate PhysX trial of the stationary dock'
"$ISAACSIM_PYTHON_EXE" scripts/run_pipe_lift.py "${lift[@]}" \
    --dock-report "${saved[0]}" --output-dir "$run" 2>&1 | tee "$run/lift.log"
grep -Fxq "[PIPE] PASSED_SIMULATED_PIPE_${scenario} []" "$run/lift.log"
echo "[PIPE REVIEW] Geometry and isolated $scenario passed. See $run"
if [[ "$change" == true ]]; then
    mapfile -t reports < <(sed -n 's/^\[PIPE\] saved: //p' "$run/lift.log")
    if [[ ${#reports[@]} != 1 || ! -s "${reports[0]}" || ! -f "${reports[0]}" ||
          -L "${reports[0]}" || "${reports[0]%/*}" != "$run" || "${reports[0]##*/}" != pipe_transfer_*.json ]]; then
        echo '[PIPE REVIEW] Missing, ambiguous or stale transfer report' >&2
        exit 2
    fi
    echo '[PIPE REVIEW] Starting separate jig clamping and tool change trial'
    "$ISAACSIM_PYTHON_EXE" scripts/run_tool_change.py ${mode:+"$mode"} \
        --transfer-report "${reports[0]}" --output-dir "$run" 2>&1 | tee "$run/change.log"
    grep -Fxq '[CHANGE] PASSED_SIMULATED_TOOL_CHANGE []' "$run/change.log"
    echo "[PIPE REVIEW] Clamping and tool change passed. See $run"
fi
if [[ "$trace" == true ]]; then
    mapfile -t changed < <(sed -n 's/^\[CHANGE\] saved: //p' "$run/change.log")
    if [[ ${#changed[@]} != 1 || ! -s "${changed[0]}" || ! -f "${changed[0]}" ||
          -L "${changed[0]}" || "${changed[0]%/*}" != "$run" || "${changed[0]##*/}" != tool_change_*.json ]]; then
        echo '[PIPE REVIEW] Missing, ambiguous or stale tool change report' >&2
        exit 2
    fi
    echo '[PIPE REVIEW] Starting separate rotary fixture and torch tracking trial'
    "$ISAACSIM_PYTHON_EXE" scripts/run_weld_trace.py ${mode:+"$mode"} \
        --change-report "${changed[0]}" --output-dir "$run" 2>&1 | tee "$run/weld.log"
    grep -Fxq '[WELD] PASSED_SIMULATED_WELD_TRACE []' "$run/weld.log"
    echo "[PIPE REVIEW] Circumferential tracking passed. See $run"
fi
if [[ "$inspect" == true ]]; then
    mapfile -t welded < <(sed -n 's/^\[WELD\] saved: //p' "$run/weld.log")
    if [[ ${#welded[@]} != 1 || ! -s "${welded[0]}" || ! -f "${welded[0]}" ||
          -L "${welded[0]}" || "${welded[0]%/*}" != "$run" || "${welded[0]##*/}" != weld_trace_*.json ]]; then
        echo '[PIPE REVIEW] Missing, ambiguous or stale weld report' >&2
        exit 2
    fi
    "$ISAACSIM_PYTHON_EXE" -m fdw_sim.visualization.inspection_route "$run/survey.json" 2>&1 | tee "$run/survey.log"
    test -s "$run/survey.json"
    echo '[PIPE REVIEW] Testing reverse tool exchange and transfer from open saddles'
    "$ISAACSIM_PYTHON_EXE" scripts/run_inspection_transfer.py ${mode:+"$mode"} \
        --weld-report "${welded[0]}" --survey "$run/survey.json" --output-dir "$run" 2>&1 | tee "$run/inspect.log"
    grep -Fxq '[INSPECT] PASSED_SIMULATED_INSPECTION_TRANSFER []' "$run/inspect.log"
    echo "[PIPE REVIEW] Inspection transfer passed. See $run"
fi
