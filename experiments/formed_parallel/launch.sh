#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
cd "${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
export FDW_MIR100_USD="$HOME/isaac_assets/Robots/MiR/mir100/mir100.usd"
export PYTHONPATH="$PWD"
v="$(xdg-user-dir VIDEOS)/FDW-Parallel-fa156dc"
export ISAACSIM_PATH="$HOME/isaac_workspace/IsaacSim/_build/linux-aarch64/release"
export ISAACSIM_PYTHON_EXE="$ISAACSIM_PATH/python.sh"
export ISAAC_NUCLEUS_DIR="$v/robot_assets"
export FDW_FANUC_CRX10IA_USD="$ISAAC_NUCLEUS_DIR/Isaac/Robots/Fanuc/crx10ia/crx10ia.usd"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 DISPLAY=:1 XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
out="$1"; shift
[[ "$out" =~ ^[a-zA-Z0-9_-]+$ ]]
mkdir "$base/$out"
log="$base/$out"
trap 's=$?; date -Ins > "$log/end"; echo $s > "$log/status"' EXIT
exec >"$log/console.log" 2>&1
exec 8>fdw_sim/logs/paper_isaac.lock
flock -n 8 || exit 4
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader |grep -vE 'gnome-remote-desktop|Xorg|gnome-shell' |grep -q '[^ ]'; then echo GPU-busy;exit 9;fi
{
date -Ins
git status -sb
git rev-parse HEAD
bash experiments/verify_base.sh || exit 12
uname -a
nvidia-smi
cat "$ISAACSIM_PATH/VERSION"
echo
printf '%q ' bash "$base/launch.sh" "$out" "$@"
echo
sha256sum "$base"/code/*.py scripts/run_parallel_line.py "$base"/inputs/survey.json "$FDW_MIR100_USD" "$base/launch.sh" "$FDW_FANUC_CRX10IA_USD"
} | tee "$log/env.txt"
(cd "$ISAAC_NUCLEUS_DIR"; sha256sum --quiet -c "$base/assets.sha256")
mkdir "$log/source"
cp -r "$base"/tests "$base"/run.sh "$base"/code "$base"/inputs "$base"/launch.sh "$base"/assets.sha256 "$log/source/"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/venv/pbb/bin/python"
"$py" -B "$log/source/code/roll.py" "$log"
"$py" -B "$log/source/tests/audit_bend.py" "$log" > "$log/bend_audit.json"
"$ISAACSIM_PYTHON_EXE" "$log/source/code/line.py" --output-dir "$log" --survey "$log/source/inputs/survey.json" --headless "$@"
grep -Fxq '[LINE] PASSED_SIMULATED_FORMED_PARALLEL []' "$log/console.log"
test -s "$log/plant.json"
