#!/usr/bin/env bash
# Run each workshop, handling, welding, inspection and sorting trial in a fresh Isaac process.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${ISAACSIM_PYTHON_EXE:?Set ISAACSIM_PYTHON_EXE to the Isaac Sim Python executable}"
workshop=(--gui --follow-amr AMR_01)
lift=()
scenario=LIFT
change=false
trace=false
inspect=false
bead=false
sort_transfer=false
mode=""
for option in "$@"; do
    case "$option" in
        --transfer) scenario=TRANSFER ;;
        --tool-change) scenario=TRANSFER; change=true ;;
        --weld-trace) scenario=TRANSFER; change=true; trace=true ;;
        --inspection-transfer) scenario=TRANSFER; change=true; trace=true; inspect=true ;;
        --sort-transfer) sort_transfer=true ;&
        --bead-inspection) scenario=TRANSFER; change=true; trace=true; inspect=true; bead=true ;;
        --headless|--capture)
            if [[ -n "$mode" ]]; then echo 'Choose one display mode' >&2; exit 2; fi
            mode=$option ;;
        *) echo "Usage: bash scripts/run_pipe_review.sh [--transfer | --tool-change | --weld-trace | --inspection-transfer | --bead-inspection | --sort-transfer] [--headless | --capture]" >&2; exit 2 ;;
    esac
done
if [[ "$mode" == --headless ]]; then workshop=(--headless); lift+=(--headless); fi
if [[ "$mode" == --capture ]]; then workshop+=(--capture-amr); lift+=(--capture); fi
if [[ "$scenario" == TRANSFER ]]; then lift+=(--transfer); fi
mkdir -p fdw_sim/logs
run=$(mktemp -d fdw_sim/logs/pipe_review_XXXXXXXX)
echo "[PIPE REVIEW] $run"

# Accept exactly one saved, nonempty report in this fresh experiment directory.
review_report() {
    local tag=$1 prefix=$2 logfile=$3
    local -a files
    mapfile -t files < <(sed -n "s/^\\[$tag\\] saved: //p" "$run/$logfile")
    if [[ ${#files[@]} != 1 || ! -s "${files[0]}" || ! -f "${files[0]}" ||
          -L "${files[0]}" || "${files[0]%/*}" != "$run" || "${files[0]##*/}" != "${prefix}_"*.json ]]; then
        echo "[PIPE REVIEW] Missing, ambiguous or stale $prefix report" >&2
        return 2
    fi
    printf '%s\n' "${files[0]}"
}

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
    loaded=$(review_report PIPE pipe_transfer lift.log)
    echo '[PIPE REVIEW] Starting separate jig clamping and tool change trial'
    "$ISAACSIM_PYTHON_EXE" scripts/run_tool_change.py ${mode:+"$mode"} \
        --transfer-report "$loaded" --output-dir "$run" 2>&1 | tee "$run/change.log"
    grep -Fxq '[CHANGE] PASSED_SIMULATED_TOOL_CHANGE []' "$run/change.log"
    echo "[PIPE REVIEW] Clamping and tool change passed. See $run"
fi
if [[ "$trace" == true ]]; then
    changed=$(review_report CHANGE tool_change change.log)
    echo '[PIPE REVIEW] Starting separate rotary fixture and torch tracking trial'
    "$ISAACSIM_PYTHON_EXE" scripts/run_weld_trace.py ${mode:+"$mode"} \
        --change-report "$changed" --output-dir "$run" 2>&1 | tee "$run/weld.log"
    grep -Fxq '[WELD] PASSED_SIMULATED_WELD_TRACE []' "$run/weld.log"
    echo "[PIPE REVIEW] Circumferential tracking passed. See $run"
fi
if [[ "$inspect" == true ]]; then
    welded=$(review_report WELD weld_trace weld.log)
    "$ISAACSIM_PYTHON_EXE" -m fdw_sim.visualization.inspection_route "$run/survey.json" 2>&1 | tee "$run/survey.log"
    test -s "$run/survey.json"
    echo '[PIPE REVIEW] Testing reverse tool exchange and transfer from open saddles'
    "$ISAACSIM_PYTHON_EXE" scripts/run_inspection_transfer.py ${mode:+"$mode"} \
        --weld-report "$welded" --survey "$run/survey.json" --output-dir "$run" 2>&1 | tee "$run/inspect.log"
    grep -Fxq '[INSPECT] PASSED_SIMULATED_INSPECTION_TRANSFER []' "$run/inspect.log"
    echo "[PIPE REVIEW] Inspection transfer passed. See $run"
fi
if [[ "$bead" == true ]]; then
    delivered=$(review_report INSPECT inspection_transfer inspect.log)
    echo '[PIPE REVIEW] Starting weld bead camera inspection'
    "$ISAACSIM_PYTHON_EXE" scripts/run_bead_inspection.py ${mode:+"$mode"} \
        --weld-report "$welded" --transfer-report "$delivered" --output-dir "$run" 2>&1 | tee "$run/bead.log"
    grep -Fxq '[BEAD] PASSED_SIMULATED_BEAD_INSPECTION []' "$run/bead.log"
    result=$(review_report BEAD bead_inspection bead.log)
    echo "[PIPE REVIEW] Bead inspection passed. See $result"
fi
if [[ "$sort_transfer" == true ]]; then
    echo '[PIPE REVIEW] Starting physical transfer to the three disposition racks'
    "$ISAACSIM_PYTHON_EXE" scripts/run_sort_transfer.py ${mode:+"$mode"} \
        --bead-report "$result" --output-dir "$run" 2>&1 | tee "$run/sort.log"
    grep -Fxq '[SORT] PASSED_SIMULATED_SORT_TRANSFER []' "$run/sort.log"
    sorted=$(review_report SORT sort_transfer sort.log)
    echo "[PIPE REVIEW] Sort transfer passed. See $sorted"
fi
