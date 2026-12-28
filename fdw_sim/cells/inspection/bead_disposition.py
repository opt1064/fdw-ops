"""Evaluate a seated tube's optical measurements through the FDW inspection gate."""
from __future__ import annotations

from numbers import Real

from fdw_sim.cells.base.cell_base import CellConfig
from fdw_sim.cells.inspection.inspection_cell import InspectionCell
from fdw_sim.messaging.bus import InMemoryBus, Topics
from fdw_sim.messaging.schemas import CellType, JobSpec, QualityPrediction
from fdw_sim.orchestrator.orchestrator import FDWOrchestrator, JobTracker


def _measurement(scan):
    score = scan.get("score")
    valid_score = isinstance(score, Real) and not isinstance(score, bool) and 0 <= score <= 1
    if scan.get("valid") is not True or not valid_score:
        # None takes the standard missing-quality path even after a prior PASS.
        return None
    score = float(score)
    return QualityPrediction(score=score, defect_risk=1.-score, confidence=1.)


def run_disposition(scans):
    """Run an isolated inspection batch once its camera measurements are complete.

    Each input carries a unique part_id, valid flag, score and optional reason.
    Invalid observations are held with zero confidence. Only a matching PASS
    may leave the inspection output buffer as eligible for the next operation.
    """
    if not isinstance(scans, (list, tuple)) or not scans:
        raise ValueError("expected a nonempty camera inspection batch")
    seen = set()
    for scan in scans:
        part = scan.get("part_id") if isinstance(scan, dict) else None
        if not isinstance(part, str) or not part.strip() or part != part.strip() or part in seen:
            raise ValueError("expected a unique, nonempty camera part_id")
        seen.add(part)

    bus = InMemoryBus()
    orch = FDWOrchestrator(bus)
    dt = orch.config.decision_period_sec
    cell_id = orch.config.process_to_cell["inspection"]
    cell = InspectionCell(CellConfig(cell_id, CellType.INSPECTION), bus,
                          default_cycle_time=dt, measurement_noise_std=0.)
    cell.boot()
    orch.register_cell(cell)
    results = []
    released = []
    holds = []
    bus.subscribe(Topics.JOB_QUARANTINED, holds.append)
    # Dispatch and consume each supplied observation on distinct decision ticks.
    # dt is logical clock time. It does not estimate the camera scan duration.
    for i, scan in enumerate(scans):
        part = scan["part_id"]
        measurement = _measurement(scan)
        job = JobSpec("SCAN_"+part, part, "tube", ["inspection"])
        # Already at the inspection bench. submit_job would request a rack pickup.
        tracker = JobTracker(job, current_location=cell_id)
        orch.active_jobs[job.job_id] = tracker
        if not cell.receive_part_with_quality(part, measurement):
            raise RuntimeError(f"inspection input refused {part}")
        cell.publish_status()
        now = (2*i+1)*2*dt
        orch.step(dt, now)
        command = cell.current_command
        if not command or command.job_id != job.job_id or command.part_id != part:
            raise RuntimeError(f"inspection dispatch mismatch for {part}")
        cell.step(dt, now+dt)
        status = orch.cell_state_cache[cell_id]
        if (not status.output_buffer.occupied or status.output_buffer.part_id != part
                or status.verdict_part_id != part):
            raise RuntimeError(f"inspection output mismatch for {part}")
        orch.step(dt, now+2*dt)
        verdict = status.inspection_verdict
        eligible = tracker.is_done
        if eligible:
            if verdict != "PASS" or measurement is None or part in orch.quarantined_parts:
                raise RuntimeError(f"release without valid PASS for {part}")
            # Stop at logical takeout. A further tick would emit JOB_COMPLETED.
            del orch.active_jobs[job.job_id]
            released.append(part)
        elif (verdict not in ("REWORK", "FAIL") or tracker.disposition != "quarantined"
              or not holds or holds[-1]["part_id"] != part or part not in orch.quarantined_parts):
            raise RuntimeError(f"quarantine not confirmed for {part}")
        if cell.output_buffer.occupied or orch.active_jobs or orch.completed_jobs:
            raise RuntimeError(f"unexpected residual job at inspection for {part}")
        reason = scan.get("reason")
        results.append(dict(part_id=part, verdict=verdict, valid=measurement is not None,
                            score=status.quality_prediction.score,
                            reason=reason if isinstance(reason, str) and reason else status.verdict_reason or "",
                            disposition="release_eligible" if eligible else "quarantined",
                            release_eligible=eligible, disposition_reason=tracker.disposition_reason))
    return dict(results=results, release_eligible=released, quarantined=list(orch.quarantined_parts),
                quarantine_events=holds, physical_shipment_verified=False, automatic_rework=False,
                counts={"PASS": cell.total_pass, "REWORK": cell.total_rework, "FAIL": cell.total_fail},
                thresholds={"PASS": cell.agent.pass_threshold, "REWORK": cell.agent.rework_threshold})
