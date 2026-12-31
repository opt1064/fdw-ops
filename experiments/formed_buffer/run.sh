#!/usr/bin/env bash
set -euo pipefail
export FDW_PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
auto="$(cd "$(dirname "$0")" && pwd)"
cd "${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
export FDW_MIR100_USD="$HOME/isaac_assets/Robots/MiR/mir100/mir100.usd"
export PYTHONPATH="$PWD"
v="$(xdg-user-dir VIDEOS)/FDW-Parallel-fa156dc"
export ISAACSIM_PATH="$HOME/isaac_workspace/IsaacSim/_build/linux-aarch64/release"
export ISAACSIM_PYTHON_EXE="$ISAACSIM_PATH/python.sh"
export ISAAC_NUCLEUS_DIR="$v/robot_assets"
export FDW_FANUC_CRX10IA_USD="$ISAAC_NUCLEUS_DIR/Isaac/Robots/Fanuc/crx10ia/crx10ia.usd"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 DISPLAY=:1 XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
n=${1:-12}
[[ "$n" == 12 ]]
mkdir -p fdw_sim/logs
work=$(mktemp -d "$PWD/fdw_sim/logs/formed_buffer_XXXXXXXX")
log="$work/run"
mkdir "$log" "$work/source"
base="$work/source/formed_parallel"
echo "Results $log"
ref="${REFERENCE:-$PWD/fdw_sim/logs/formed_parallel_QOVL075f/formed/formed_line_20261230_233251_138443ae.json}"
trap 's=$?; date -Ins > "$log/end"; echo $s > "$log/status"' EXIT
exec >"$log/console.log" 2>&1
exec 8>fdw_sim/logs/paper_isaac.lock
flock -n 8 || exit 4
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader |grep -vE 'gnome-remote-desktop|Xorg|gnome-shell' |grep -q '[^ ]'; then echo GPU-busy;exit 9;fi
cp -r "$auto" "$auto/../formed_adaptive" "$auto/../formed_auto" "$auto/../formed_parallel" "$work/source/"
echo "a25bdde0516b99f89730b4c93c077df3da8c1b2169e904144d238b202c068dbc  $ref" | sha256sum -c -
auto="$work/source/formed_buffer"
{
date -Ins
git status -sb
git rev-parse HEAD
bash experiments/verify_base.sh || exit 12
uname -a
nvidia-smi
cat "$ISAACSIM_PATH/VERSION"
echo
printf '%q ' bash experiments/formed_buffer/run.sh "$n"
echo
sha256sum fdw_sim/visualization/scene_builder.py "$auto"/../formed_auto/{runtime12,dispatch}.py "$auto"/*.py "$auto/run.sh" "$ref" "$base"/code/*.py scripts/run_parallel_line.py "$base"/inputs/survey.json "$FDW_MIR100_USD" "$base/launch.sh" "$FDW_FANUC_CRX10IA_USD"
} | tee "$log/env.txt"
(cd "$ISAAC_NUCLEUS_DIR"; sha256sum --quiet -c "$base/assets.sha256")
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/venv/pbb/bin/python"
"$py" -B "$base/code/roll.py" "$log"
"$py" -B "$base/tests/audit_bend.py" "$log" > "$log/bend_audit.json"
"$ISAACSIM_PYTHON_EXE" "$auto/line.py" --reference "$ref" --plates "$n" --output-dir "$log" --survey "$base/inputs/survey.json" --headless --record --policy LIVE --clean
grep -Fxq '[LINE] PASSED_SIMULATED_FORMED_BUFFER []' "$log/console.log"
test -s "$log/plant.json"
