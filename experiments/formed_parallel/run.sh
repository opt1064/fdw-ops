#!/usr/bin/env bash
set -euo pipefail
export FDW_PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
src="$(cd "$(dirname "$0")" && pwd)"
cd "${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
mkdir -p fdw_sim/logs
work=$(mktemp -d "$PWD/fdw_sim/logs/formed_parallel_XXXXXXXX")
cp -r "$src"/{code,inputs,tests,run.sh,assets.sha256,launch.sh} "$work/"
echo "Results: $work/formed"
case "${1:-clean}" in
    demo) flags=(--record);;
    clean) flags=(--record --clean);;
    data) flags=(--clean);;
    *) echo 'Use demo, clean or data' >&2; exit 2;;
esac
bash "$work/launch.sh" formed --policy LIVE "${flags[@]}"
tail -8 "$work/formed/console.log"
