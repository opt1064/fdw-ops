"""Inspect a rendered circumferential seam with the inspection station RGB camera."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weld-report", type=Path, required=True)
    parser.add_argument("--transfer-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"fdw_sim/logs")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    from fdw_sim.visualization.experiment_log import ExperimentLog
    log = ExperimentLog(args.output_dir, prefix="bead_inspection")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless, "anti_aliasing": 0,
                         "renderer": "PathTracing", "samples_per_pixel_per_frame": 1,
                         "max_bounces": 3, "denoiser": True,
                         "extra_args": ["--/app/useFabricSceneDelegate=false"],
                         "disable_viewport_updates": args.headless})
    report = dict(status="FAILED", errors=[], real_weld_quality_verified=False,
                  physical_rotation_verified=False, internal_defects_inspected=False)
    try:
        try:
            run(app, args, log, report)
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = "FAILED"
            report["errors"].append(f"{type(exc).__name__}: {exc}")
            log.exception("bead inspection", exc)
        log.save(report)
        print("[BEAD] saved:", log.output, flush=True)
        print("[BEAD]", report["status"], report["errors"], flush=True)
        return 0 if report["status"] == "PASSED_SIMULATED_BEAD_INSPECTION" else 2
    finally:
        app.close()


def validate_handoff(transfer, weld_name):
    """Only inspect matching, supported and released transfer output."""
    import numpy as np
    from fdw_sim.visualization.inspection_bench import SEAT_WORLD_M
    from fdw_sim.visualization.inspection_evidence import InspectionEvidence, PHASES
    if (transfer["status"] != "PASSED_SIMULATED_INSPECTION_TRANSFER" or transfer["errors"] != []
            or transfer["weld_report"] != weld_name or transfer["passed_phases"] != len(PHASES)
            or transfer["simulated_reverse_tool_change_verified"] is not True
            or transfer["route"]["static_route_verified"] is not True
            or transfer["fixture"]["pipe_attachment"] is not False
            or transfer["fixture"]["pipe_pose_writes_during_test"] is not False
            or transfer["mass_kg"] != .25 or transfer["dt_sec"] != 1/120):
        raise ValueError("missing verified handoff for this weld")
    evidence = InspectionEvidence(transfer["dt_sec"], transfer["source_m"], transfer["target_m"])
    started = False
    for r in transfer["samples"]:
        started |= r["phase"] == PHASES[0]
        if started:
            evidence.update(r)
    result = evidence.result()
    if (result["errors"] or not np.allclose(result["final_center_m"], transfer["final_center_m"], atol=1e-7)
            or not np.allclose(np.add(transfer["stage_origin_m"], transfer["target_m"]), SEAT_WORLD_M)
            or not np.linalg.norm(np.add(transfer["stage_origin_m"], result["final_center_m"])-SEAT_WORLD_M) < .003):
        raise ValueError("inspection needs valid release and measured V support")
    return np.add(transfer["stage_origin_m"], result["final_center_m"])-SEAT_WORLD_M


def scan(app, cams, station, index, directory, hud):
    from PIL import Image
    import hashlib
    from fdw_sim.cells.inspection.bead_vision import N, STEP_DEG, measure, summarize
    station.select(index)
    station.active.set_angle(0.)
    station.move_view(0.)
    part = f"TUBE_{index+1:02d}"
    print("[BEAD] scanning", part, flush=True)
    for _ in range(3):
        cams.read(2)
    rows = []
    skipped = 0
    # A renderer may return the preceding exposure. Match the on-pipe code
    # against the request queue and drain the pipeline at the end of each turn.
    for tick in range(N+5):
        if not app.is_running():
            raise RuntimeError("inspection interrupted")
        command = min(tick, N)
        station.active.set_angle(command*STEP_DEG)
        station.move_view(min(1., command/64.))
        frames = cams.read(1)
        rgb = frames[0]
        row = measure(rgb, station.calibration)
        expected = len(rows)
        if row["sector"] != expected % N:
            if expected and row["sector"] == expected-1 and skipped < 3:
                skipped += 1
                continue
            raise ValueError(f"optical index mismatch {row['sector']} at {expected}")
        if command-expected not in (0, 1, 2):
            raise ValueError("unmatched camera exposure")
        if expected == N:
            if row["gap"] != rows[0]["gap"] or command != N:
                raise ValueError("inconsistent optical closure")
            break
        row.update(command_deg=command*STEP_DEG, rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
        serial = index*N+expected
        row["image_index"] = serial
        # Save the unmodified rows actually measured even without video capture.
        y = row["sample_y_px"]
        Image.fromarray(rgb[y-3:y+4]).save(directory/"strips"/f"{serial:05d}.png")
        if len(frames) == 2:
            for name, frame in zip(("sensor", "overview"), frames):
                Image.fromarray(frame).save(directory/name/f"{serial:05d}.png", compress_level=1)
        rows.append(row)
        if hud is not None:
            hud.text = f"{part}    {len(rows)*STEP_DEG:.0f} / 360 deg    |    Gap sectors  {sum(s['gap'] for s in rows)}"
        if len(rows) % 45 == 0:
            print(f"[BEAD] {part} {len(rows)*STEP_DEG:.0f} deg", flush=True)
    else:
        raise ValueError("incomplete camera rotation")
    return dict(part_id=part, observations=rows, closure_sector=row["sector"],
                duplicate_exposures_discarded=skipped, **summarize(rows))


def run(app, args, log, report):
    import omni.usd
    from fdw_sim.visualization.bead_camera import Station, Cameras, CASES
    from fdw_sim.cells.inspection.bead_disposition import run_disposition
    from fdw_sim.cells.inspection.bead_vision import N, STEP_DEG, GAP_SCALE_MM

    prior = json.loads(args.weld_report.read_text(encoding="utf-8"))
    transfer = json.loads(args.transfer_report.read_text(encoding="utf-8"))
    offset = validate_handoff(transfer, args.weld_report.name)
    ctx = omni.usd.get_context()
    if not ctx.new_stage():
        raise RuntimeError("expected a new optical experiment stage")
    station = Station(ctx.get_stage(), prior, offset)
    directory = log.output.with_suffix(".frames")
    for name in (["strips", "sensor", "overview"] if args.capture else ["strips"]):
        (directory/name).mkdir(parents=True)
    report.update(camera=station.calibration, weld_report=args.weld_report.name,
                  transfer_report=args.transfer_report.name, measured_offset_m=offset.tolist(),
                  gap_scale_mm=GAP_SCALE_MM, scope="synthetic RGB appearance and logical disposition",
                  specimens=[p.metadata for p in station.parts], scans=[], physical_shipment_verified=False)
    hud = None
    if not args.headless:
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport
        get_active_viewport().camera_path = station.camera
        window = ui.Window("FDW  |  Optical inspection", width=495, height=175)
        # Keep the measurement stripe unobstructed in the default 1440x900 UI.
        window.position_x = 52
        window.position_y = 635
        with window.frame:
            with ui.VStack():
                hud = ui.Label("Preparing camera", style={"font_size": 21})
                results_label = ui.Label("Scanning the ring in 2 degree steps", style={"font_size": 19})
    cams = Cameras(station, args.capture)
    try:
        for index in range(len(CASES)):
            part = f"TUBE_{index+1:02d}"
            try:
                scan_result = scan(app, cams, station, index, directory, hud)
            except ValueError as exc:
                scan_result = dict(part_id=part, valid=False, score=0., reason=str(exc))
            report["scans"].append(scan_result)
            log.event("OPTICAL_SCAN", **{k:v for k,v in scan_result.items() if k != "observations"})
            if not scan_result["valid"]:
                break
    finally:
        cams.close()
    batch = run_disposition(report["scans"])
    report["disposition"] = batch
    for s, r in zip(report["scans"], batch["results"]):
        print("[BEAD]", s["part_id"], r["verdict"], r["score"], r["disposition"], s["reason"], flush=True)
        log.event("DISPOSITION", **r)
    if hud is not None:
        import time
        hud.text = "Inspection results"
        results_label.text = "\n".join(f"{r['part_id']}   {r['verdict']}   {r['score']:.3f}   {r['disposition']}"
                                        for r in batch["results"])
        stop = time.monotonic()+10.
        while app.is_running() and time.monotonic() < stop:
            app.update()
    # Test expectations are compared only after the cell consumes the RGB scores.
    if (not all(s["valid"] for s in report["scans"])
            or [r["verdict"] for r in batch["results"]] != ["PASS", "REWORK", "FAIL"]
            or any(abs(s["gap_deg"]-m["synthetic_gap_deg"]) > STEP_DEG
                   for s,m in zip(report["scans"], report["specimens"]))):
        raise ValueError("control or camera validation failed")
    counts = {path.name: len(list(path.glob("*.png"))) for path in directory.iterdir()}
    if any(count != N*len(CASES) for count in counts.values()):
        raise RuntimeError("incomplete inspection recording")
    report.update(status="PASSED_SIMULATED_BEAD_INSPECTION", optical_inspection_verified=True,
                  capture=dict(directory=str(directory), images=counts, full_rgb=args.capture))


if __name__ == "__main__":
    raise SystemExit(main())
