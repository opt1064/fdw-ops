"""Regrade saved exposures with no scene, weld trace or defect labels."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdw_sim.cells.inspection.bead_replay import replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--strips", action="store_true")
    args = parser.parse_args()
    print(json.dumps(replay(json.loads(args.report.read_text(encoding="utf-8")),
                            args.frames or args.report.with_suffix(".frames"), strips=args.strips), indent=2))
