#!/usr/bin/env bash
set -euo pipefail
export FDW_PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
src="$(cd "$(dirname "$0")" && pwd)"
cd "${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
case ${1:-demo} in
  demo) flags=(--record);;
  data) flags=();;
  *) echo "use demo or data"; exit 2;;
esac
mkdir -p fdw_sim/logs
out="$(mktemp -d "$PWD/fdw_sim/logs/rolling_XXXXXXXX")"
echo "Results: $out"
exec > "$out/console.log" 2>&1
trap 'rc=$?; date -Ins > "$out/end";echo "$rc" > "$out/status"' EXIT
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export ISAACSIM_PATH="$HOME/isaac_workspace/IsaacSim/_build/linux-aarch64/release"
export ISAACSIM_PYTHON_EXE="$ISAACSIM_PATH/python.sh"
export FDW_MIR100_USD="$HOME/isaac_assets/Robots/MiR/mir100/mir100.usd"
export DISPLAY=:1 XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
py="$HOME/venv/pbb/bin/python"
exec 8>fdw_sim/logs/paper_isaac.lock
flock -n 8 || exit 4
if nvidia-smi --query-compute-apps=process_name --format=csv,noheader |grep -vE 'gnome-remote-desktop|Xorg|gnome-shell' |grep -q '[^ ]'; then echo GPU-busy; exit 9;fi
mkdir "$out/source"
cp -r "$src"/{code,tests,run.sh} "$out/source/"
{
date -Ins
git status -sb
git rev-parse HEAD
bash experiments/verify_base.sh || exit 12
uname -a; nvidia-smi; cat "$ISAACSIM_PATH/VERSION"; echo
"$py" -c 'import sys,numpy as np;print(sys.version,np.__version__)'
printf '%q ' bash "$src/run.sh" "${1:-demo}";echo
sha256sum "$out"/source/code/*.py "$out"/source/run.sh "$FDW_MIR100_USD"
} | tee "$out/env.txt"
"$py" -B "$out/source/code/roll.py" "$out" --controls
"$py" -B "$out/source/tests/audit_bend.py" "$out" > "$out/bend_audit.json"
"$ISAACSIM_PYTHON_EXE" "$out/source/code/line.py" "$out" "${flags[@]}"
grep -Fxq '[ROLL] PASSED' "$out/console.log"
"$py" -B "$out/source/tests/audit_transfer.py" "$out" > "$out/transfer_audit.json"
"$py" -B "$out/source/tests/audit_bend.py" "$out" > "$out/link_audit.json"
echo 'DONE'
