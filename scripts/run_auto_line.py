"""Run one unattended scheduling experiment and write an offline player, CSV and audit log."""
import argparse
import json
import logging
from pathlib import Path
import sys
import tempfile
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdw_sim.visualization.auto_line import optimize
from fdw_sim.visualization.auto_metrics import write_csv
from scripts.auto_dashboard import render


def run(n, out):
    report = optimize(n)
    data = report["comparison"]
    page = render(report)
    payload = json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    out.mkdir(parents=True, exist_ok=True)
    player = out/"FDW_Auto.html"
    (out/"FDW_Auto.json").write_text(payload+"\n", encoding="utf-8")
    write_csv(out/"FDW_Auto_KPI.csv", data)
    player.write_text(page, encoding="utf-8")
    for key in ("baseline", "dynamic"):
        stats = data[key]
        print(f"{key:8} {stats['duration_s']:.1f}s  {stats['throughput_per_hour']:.3f}/h  "
              f"PASS {stats['passed']}  FAIL {stats['failed']}  REWORK {stats['reworks']}")
    print(report["status"], report["scope"])
    print(f"Selected {report['selected']}   minimum center distance {report['fleet']['min_center_distance_m']:.3f}m")
    print(player.resolve())
    return player


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, choices=range(10, 21), default=12)
    parser.add_argument("--out", type=Path, help="output directory (default: fresh directory under fdw_sim/logs)")
    parser.add_argument("--gui", action="store_true", help="open offline animation in the default web browser")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    out = args.out
    if out is None:
        base = ROOT/"fdw_sim/logs"
        base.mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="auto_line_", dir=base))
    player = run(args.count, out)
    if args.gui and not webbrowser.open(player.resolve().as_uri()):
        print("Open the HTML file above to view playback.", file=sys.stderr)


if __name__ == "__main__":
    main()
