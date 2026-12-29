#!/usr/bin/env bash
# Single-stage production. Only the static workshop survey may be reused.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${ISAACSIM_PYTHON_EXE:?Set the Isaac Sim Python path}"
mkdir -p fdw_sim/logs
run=$(mktemp -d "$PWD/fdw_sim/logs/production_XXXXXXXX")
echo "[LINE] $run"
survey=${FDW_LINE_SURVEY:-}
if [[ -z "$survey" ]]; then
    survey=$run/survey.json
    "$ISAACSIM_PYTHON_EXE" -m fdw_sim.visualization.inspection_route "$survey"
fi
[[ -s "$survey" ]] || { echo "Missing workshop survey"; exit 2; }
for arg in "$@"; do
    case "$arg" in
        --output-dir*|--survey*) echo "Set FDW_LINE_SURVEY to reuse an existing map. Output directories are automatic."; exit 2 ;;
    esac
done
"$ISAACSIM_PYTHON_EXE" scripts/run_production_line.py --survey "$survey" --output-dir "$run" "$@" 2>&1 | tee "$run/console.log"
reports=("$run"/production_line_*.json)
[[ ${#reports[@]} == 1 && -s "${reports[0]}" ]] || { echo "Missing or ambiguous line report"; exit 2; }
grep -Fxq '[LINE] PASSED_SIMULATED_PRODUCTION_LINE []' "$run/console.log"
"${FDW_AUDIT_PYTHON:-python3}" scripts/replay_production_line.py "${reports[0]}" | tee "$run/audit.log"
