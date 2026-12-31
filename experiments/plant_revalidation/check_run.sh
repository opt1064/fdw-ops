#!/usr/bin/env bash
# Read-only analysis of a completed run. Do not confuse line completion with verification.
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
run="$(realpath "${1:?pass the plant or baseline directory}")"
cd "${FDW_PROJECT_ROOT:-$HOME/isaac_workspace/projects/fdw-ops-review}"
export PYTHONPATH="$PWD"
py="${FDW_AUDIT_PYTHON:-$HOME/venv/pbb/bin/python}"
grep -Fxq 0 "$run/status"
out="$(mktemp -d "$(dirname "$run")/read_XXXXXXXX")"
echo "Audit output $out"
"$py" -B "$base/audit/verify.py" "$run" --out "$out/handoffs"
rc=0
"$py" -B "$base/checks/replay_plant.py" "$run" > "$out/strict.json" || rc=$?
"$py" -B - "$out/strict.json" <<'PY'
from pathlib import Path
import json,sys
r=json.loads(Path(sys.argv[1]).read_bytes())
print('Strict check',r['verified'],'Release failures',len(r['release_failures']),'of',r['release_checks'])
PY
exit "$rc"
