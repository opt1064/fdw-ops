#!/usr/bin/env bash
# DGX Spark, dry FANUC approach or optical welding only.
set -euo pipefail
export FDW_PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
src="$(cd "$(dirname "$0")" && pwd)"
repo="${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
cd "$repo"
mode="${1:-mid}"
case "$mode" in
  all|extra) capture=();;
  mid|pilot|seam) capture=(--capture);;
  *) echo 'Choose all, extra, mid, pilot or seam' >&2; exit 2;;
esac
asset="$(xdg-user-dir VIDEOS)/FDW-Parallel-fa156dc/robot_assets"
(cd "$asset"; sha256sum --quiet -c "$src/assets.sha256")
mkdir -p fdw_sim/logs
work="$(mktemp -d "$repo/fdw_sim/logs/revalidation_XXXXXXXX")"
cp -r "$src"/{code,inputs,launch.sh} "$work/"
echo "Results in $work/$mode"
bash "$work/launch.sh" "$mode" --mode "$mode" --brake "${capture[@]}"
tail -5 "$work/$mode/console.log"
