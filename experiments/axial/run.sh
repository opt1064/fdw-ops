#!/usr/bin/env bash
set -euo pipefail
export FDW_PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
src="$(cd "$(dirname "$0")" && pwd)"
cd "${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
mkdir -p fdw_sim/logs
work=$(mktemp -d "$PWD/fdw_sim/logs/axial_XXXXXXXX")
cp -r "$src"/{code,inputs,assets.sha256,launch.sh} "$work/"
echo "Results: $work/axial"
case "${1:-demo}" in
    demo) flags=(--record);;
    clean) flags=(--record --clean);;
    data) flags=();;
    *) echo 'Use demo, clean or data' >&2; exit 2;;
esac
bash "$work/launch.sh" axial --policy LIVE "${flags[@]}"
tail -8 "$work/axial/console.log"
