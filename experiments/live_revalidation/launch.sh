#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
cd "${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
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
sha256sum "$base"/code/*.py "$base"/code/*.json "$base"/code/frozen/*.py "$base"/inputs/cases.json "$base/launch.sh" "$FDW_FANUC_CRX10IA_USD"
} | tee "$log/env.txt"
mkdir "$log/source"
cp -r "$base"/code "$base"/inputs "$base"/launch.sh "$log/source/"
"$ISAACSIM_PYTHON_EXE" "$log/source/code/execute.py" --out "$log" "$@"
test -s "$log/complete.json"
