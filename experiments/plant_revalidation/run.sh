#!/usr/bin/env bash
# Keep simulator outputs in the local ignored fdw_sim/logs tree, never overwrite.
set -euo pipefail
export FDW_PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
src="$(cd "$(dirname "$0")" && pwd)"
repo="${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
cd "$repo"
mode="${1:-LIVE}"
case "$mode" in
    LIVE|P|both|clean|dock) ;;
    *) echo "Expected LIVE, P, both, clean or dock" >&2; exit 2;;
esac
mkdir -p fdw_sim/logs
out="$(mktemp -d "$repo/fdw_sim/logs/plant_XXXXXXXX")"
cp -r "$src"/{code,inputs,launch.sh,assets.sha256} "$out/"
echo "Results: $out"
if [[ "$mode" == dock ]]; then
    bash "$out/launch.sh" dock --policy LIVE --dock-check
fi
if [[ "$mode" == LIVE || "$mode" == both ]]; then
    bash "$out/launch.sh" plant --policy LIVE --record
fi
if [[ "$mode" == P || "$mode" == both ]]; then
    bash "$out/launch.sh" baseline --policy P
fi
if [[ "$mode" == clean ]]; then
    bash "$out/launch.sh" clean --policy LIVE --clean
fi
echo "Finished: $out"
