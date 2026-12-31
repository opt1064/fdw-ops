#!/usr/bin/env bash
# Keep the exact simulator base used for the reference runs. Experiment
# revisions may be committed on top. Verify the checked-out files as well.
set -euo pipefail
readonly base=8265e004c97603c96e1553ffeaa53a12f8b8215f
git merge-base --is-ancestor "$base" HEAD || {
    echo "Missing reference history. Use a full clone with $base." >&2
    exit 12
}
git diff --quiet "$base" -- fdw_sim scripts || {
    echo 'Simulator or scripts differ from the reference revision.' >&2
    exit 12
}
if [[ -n "$(git ls-files --others --exclude-standard -- fdw_sim scripts)" ]]; then
    echo 'Unexpected files in the simulator or script tree.' >&2
    exit 12
fi
printf 'Simulator reference %s\n' "$base"
