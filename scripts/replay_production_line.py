"""Offline audit of one production line report and its original camera exposures."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fdw_sim.visualization import inspection_transfer as outbound, pipe_transfer, sort_transfer, tool_change
from fdw_sim.visualization import weld_trace as trace
from fdw_sim.visualization.inspection_bench import BASE_WORLD_M, SEAT_WORLD_M
from fdw_sim.visualization.inspection_evidence import InspectionEvidence
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization.line_camera import _calibrate, replay_scan
from fdw_sim.visualization.line_supply import SupplyRoute
from fdw_sim.visualization.line_welding import _material_frame
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
from fdw_sim.visualization.pipe_lift import seated_center
from fdw_sim.visualization.production_line import FeedingAudit, check_rest, decision, sequence, verify_result
from fdw_sim.visualization.sort_racks import RACKS
from fdw_sim.visualization.tool_change_evidence import evaluate_change, guard_tools, require_clamp, require_seats
from fdw_sim.visualization.weld_evidence import evaluate_weld, gate_arc


DT = 1/120
BASE = np.subtract(BASE_WORLD_M, PIPE_BASE_XYZ_M)
SEAT = np.subtract(SEAT_WORLD_M, PIPE_BASE_XYZ_M)


def _match(expected, saved, key):
    """Allow only numerical roundoff between ARM and x86 reductions."""
    if isinstance(expected, dict):
        if isinstance(saved, dict) and expected.keys() == saved.keys():
            for k, value in expected.items():
                _match(value, saved[k], f"{key}.{k}")
            return
    elif isinstance(expected, (list, tuple)):
        if isinstance(saved, (list, tuple)) and len(expected) == len(saved):
            for i, (a, b) in enumerate(zip(expected, saved)):
                _match(a, b, f"{key}[{i}]")
            return
    elif isinstance(expected, (float, np.floating)):
        if type(saved) in (int, float) and math.isclose(expected, saved, abs_tol=1e-11, rel_tol=1e-10):
            return
    elif type(saved) is type(expected) and expected == saved:
        return
    raise ValueError(f"recorded {key} mismatch")


def _schedule(report, feed, route):
    plan = sequence(feed, route)
    _match(plan, report["sequence"], "sequence")
    total = sum(round(duration/DT) for _, _, duration in plan)
    rows, physics = report["samples"], report["physics"]
    if (report["dt_sec"] != DT or len(rows) != total
            or physics["completed_physics_steps"] != total or physics["manual_step_failed"] is not False
            or physics["physics_step_backend"] != "direct_physx_simulate_fetch"
            or physics["explicit_physics_time_sec"] != total*DT):
        raise ValueError("incomplete physical record")
    if "capture" in report:
        capture = report["capture"]
        if (not 0 < capture["fps"] <= 1/DT or capture["complete"] is not True or capture["missing_or_incomplete"] != []
                or capture["error"] is not None or capture["saved"] != capture["expected"]
                or capture["saved"] != total // round(1/(capture["fps"]*DT))):
            raise ValueError("inconsistent recording summary")
    sections, start = {}, 0
    for group, phase, seconds in plan:
        if group == "VISION":
            if start != report["scan_step"]:
                raise ValueError("camera scan occurred outside the inspection stop")
            continue
        end = start + round(seconds/DT)
        data = rows[start:end]
        if any(r["group"] != group or r["phase"] != phase or r["time_s"] != (i+1)*DT
               for i, r in enumerate(data, start=start)):
            raise ValueError(f"phase or time mismatch {group} {phase}")
        sections.setdefault(group, []).extend(data)
        start = end
    return sections


def _feedback(rows):
    """Cross phase boundaries so a body or a receiver arm cannot jump between tests."""
    for key, width in (("q_rad", 6), ("receiver_rad", 6), ("center_m", 3), ("axis", 3),
                       ("tcp_m", 3), ("cradle_m", 3), ("pads_n", 2), ("source_n", 4),
                       ("target_n", 4), ("clamp_n", 4), ("cradle_n", 4), ("infeed_n", 4)):
        values = np.array([r[key] for r in rows])
        if (values.shape != (len(rows), width) or values.dtype.kind not in "fiu"
                or not np.isfinite(values).all() or key.endswith("_n") and values.min() < 0.):
            raise ValueError(f"invalid feedback {key}")
        if key == "center_m" and np.linalg.norm(np.diff(values, axis=0), axis=1).max() > 1.55*DT:
            raise ValueError("discontinuous pipe motion")
        if key in ("q_rad", "receiver_rad") and np.abs(np.diff(values, axis=0)).max() > .1:
            raise ValueError(f"discontinuous {key}")
        if key == "axis" and (abs(np.linalg.norm(values, axis=1)-1.).max() > .001
                              or np.linalg.norm(np.diff(values, axis=0), axis=1).max() > .1):
            raise ValueError("invalid pipe axis")
    for r in rows:
        if (not 0. <= r["other_n"] <= .01 or not math.isfinite(r["yaw_rad"])
                or r["rack_n"].keys() != RACKS.keys()
                or any(len(forces) != 4 or any(not 0. <= f < math.inf for f in forces)
                       for forces in r["rack_n"].values())):
            raise ValueError("invalid contacts or chassis feedback")
        if r["group"] != "SORT" and any(max(f) > .01 for f in r["rack_n"].values()):
            raise ValueError("rack contact before sorting")


def _tube(report, mobile):
    part = report["part_id"]
    body, station = report["fixture"], report["station"]
    if (not re.fullmatch(r"TUBE_[0-9]{2,6}", part) or body["block_path"] != "/World/"+part
            or body["mass_kg"] != .25 or body["gravity_m_s2"] != 9.81
            or body["pipe_attachment"] is not False or body["pipe_pose_writes_during_test"] is not False
            or report["synthetic_gap_deg"] not in (0, 11, 36)
            or report["physical_rotation_verified"] is not False or report["wheel_physics_verified"] is not False
            or report["real_weld_quality_verified"] is not False or report["physical_shipment_verified"] is not False):
        raise ValueError("unexpected tube or simulation scope")
    _match(PIPE_BASE_XYZ_M, report["stage_origin_m"], "stage origin")
    _match(mobile.tolist(), report["mobile_seat_m"], "mobile seat")
    _match(BASE.tolist(), station["base_m"], "receiver base")
    _match(SEAT.tolist(), station["seat_m"], "inspection seat")
    outputs = report["outputs"]
    labels = ("FrontLeft", "FrontRight", "RearLeft", "RearRight")
    for support in (body["jig"], report["cradle"], station, *outputs.values()):
        if (support["support_paths"] != [support["root_path"]+"/"+label for label in labels]
                or support["physical"] is not True or support["pipe_radius_m"] != .0525
                or support["pipe_length_m"] != .525):
            raise ValueError("invalid support geometry")
    if (set(outputs) != set(RACKS) or body["support_paths"] != body["jig"]["support_paths"]
            or body["target_support_paths"] != (report["cradle"]["support_paths"]+station["support_paths"]
            +report["clamps"]["pad_paths"]+report["feeder"]["support_paths"]
            +[path for name in RACKS for path in outputs[name]["support_paths"]])):
        raise ValueError("mismatched force channels")
    for name, coords in RACKS.items():
        rack = outputs[name]
        if rack["root_path"] != "/World/SortRacks/"+name:
            raise ValueError("rack identity mismatch")
        _match((BASE+outbound.TURN @ coords).tolist(), rack["center_stage_m"], name)


def _carrier(report, route, mobile):
    _match(route.audit(report["survey"]), report["route"], "inspection route")
    target, heading, t = mobile.copy(), 0., 0
    for r in report["samples"]:
        if r["group"] == "SUPPLY":
            continue  # Checked by SupplyRoute.check().
        if r["phase"] == "TRANSPORT":
            t += 1
            x, y, heading = route.sample(t*DT)
            target[:2] = np.subtract([x, y], PIPE_BASE_XYZ_M[:2])
        if (math.dist(target, r["cradle_m"]) > .001
                or abs(math.remainder(r["yaw_rad"]-heading, math.tau)) > .001):
            raise ValueError("AMR deviated from the surveyed route")


def _transfer(rows, audit):
    previous = None
    for r in rows:
        if r["phase"] != previous:
            previous = r["phase"]
            audit.before(previous)
        audit.update(r)
    return audit.finish()


def _tools(sections):
    coupling, returning = sections["COUPLE"], sections["RETURN"]
    slides = np.asarray([r["clamp_stroke_m"] for r in coupling])
    if (slides.shape != (len(coupling), 4) or not np.isfinite(slides).all()
            or abs(slides[0]).max() > .001 or slides.min() < -.001 or slides.max() > .039
            or abs(slides[-1]-.032).max() > .003):
        raise ValueError("inconsistent clamp stroke")
    for r in coupling+sections["TRACE"]+returning+sections["RELEASE"]:
        if (r["jig_n"] != r["source_n"] or
                max(r["pads_n"]+r["cradle_n"]+r["target_n"]+r["infeed_n"]) > .01):
            raise ValueError("unexpected weld fixture contact")
        if r["group"] == "COUPLE":
            guard_tools(r)
        elif r["group"] == "TRACE":
            # Ownership of the deployed torch is unchanged until it is parked.
            outbound.check_locks(dict(r, phase="LEAVE_SEAM"))
        else:
            outbound.check_locks(r)
    for i, r in enumerate(coupling):
        phase = r["phase"]
        if phase in tool_change.SWITCH and phase != coupling[i-1]["phase"]:
            require_clamp(coupling[:i], trace.TARGET, DT)
            tool_change.gate_dock(coupling[:i], phase, DT)
            for prev in coupling[i-30:i]:
                require_seats(prev, both=True)
    for i, r in enumerate(returning):
        if r["phase"] not in ("RELEASE_TORCH", "LOCK_GRIPPER") or r["phase"] == returning[i-1]["phase"]:
            continue
        key = "torch_rack" if r["phase"] == "RELEASE_TORCH" else "gripper_mount"
        for prev in returning[i-30:i]:
            outbound.check_seats(prev, both=True)
            if (not 0. <= prev[key+"_error_m"] < .001 or not 0. <= prev[key+"_error_rad"] < .01
                    or math.dist(prev["flange_m"], returning[i-1]["flange_m"]) >= .0002):
                raise ValueError("reverse tool exchange without stable support")
    held = coupling[-60:]+sections["TRACE"]+returning
    for i in range(61, len(held)+1, 12):
        require_clamp(held[i-60:i], trace.TARGET, DT)
    require_clamp(held, trace.TARGET, DT)
    for last in sections["RELEASE"]:
        check_rest(last, trace.TARGET, "source_n")
    if any(max(last["clamp_n"]) > .01 for last in sections["RELEASE"][-12:]):
        raise ValueError("unreleased clamp")
    return verify_result(evaluate_change(coupling, trace.TARGET, DT))


def _welding(report, rows):
    weld = report["weld_samples"]
    if len(weld) != len(rows):
        raise ValueError("weld time range mismatch")
    result = verify_result(evaluate_weld(weld, DT))
    start = 0
    for i, (r, w) in enumerate(zip(rows, weld)):
        if i and rows[i-1]["phase"] != r["phase"]:
            start = i
        progress = (trace.profile((i-start+1)*DT)[0] if r["phase"] == "WELD"
                    else float(r["phase"] in ("POSTFLOW", "RETRACT")))
        _match(trace.START+math.tau*progress, w["desired_angle_rad"], "weld trajectory")
        _match(trace.SPIN*progress, w["fixture_rad"], "optical spindle")
        body = np.asarray(w["body_pose"], float)
        if (r["phase"] != w["phase"] or w["time_s"] != (i+1)*DT or r["q_rad"] != w["q_rad"]
                or body.shape != (4, 4) or not np.isfinite(body).all()
                or math.dist(r["center_m"], body[:3, 3]) > 1e-8 or math.dist(r["axis"], body[:3, 1]) > 1e-8
                or r["torch_mount_error_m"] != w["mount_error_m"] or r["torch_mount_error_rad"] != w["mount_error_rad"]
                or not 0 <= w["display_error_m"] < .0001 or not 0 <= w["fk_tcp_error_m"] < .001):
            raise ValueError("weld and physics samples disagree")
        _match(math.dist(w["tcp_m"], w["fk_tcp_m"]), w["fk_tcp_error_m"], "weld FK")
        _match(math.dist(w["tcp_m"], r["torch_tcp_m"]), w["display_error_m"], "displayed TCP")
        frame, sleeve = _material_frame(body, w["fixture_rad"])
        _match(frame.tolist(), w["pipe_pose"], "material frame")
        _match(sleeve, w["sleeve_rad"], "optical rotation")
        if w["arc"]:
            for key, value in gate_arc(w).items():
                _match(value, w[key], "arc."+key)
    result.update(pipe_path=report["fixture"]["block_path"], synthetic_gap_deg=float(report["synthetic_gap_deg"]),
                  bead_sections=720, physical_rotation_verified=False, prescribed_optical_rotation=True,
                  pipe_pose_writes_during_test=False, pose_fields={"body_pose": "PhysX pipe", "pipe_pose": "optical sleeve"},
                  max_fk_tcp_error_m=max(r["fk_tcp_error_m"] for r in weld),
                  max_display_error_m=max(r["display_error_m"] for r in weld))
    return result


def _delivery(rows):
    audit = InspectionEvidence(DT, trace.TARGET, SEAT)
    prev = None
    for row in rows:
        phase = row["phase"]
        if prev != phase:
            if phase.endswith("_LIFT"):
                audit.require_pick()
            elif phase.endswith("_OPEN"):
                audit.require_release()
            elif phase == "TRANSPORT":
                audit.require_departure()
            prev = phase
        if max(row["infeed_n"]+row["clamp_n"]) > .01:
            raise ValueError("foreign support during inspection delivery")
        audit.update(row)
    return verify_result(audit.result())


def _vision(report, clear, directory, strips):
    for row in clear:
        check_rest(row, SEAT, "target_n")
        if max(row["infeed_n"]+row["clamp_n"]+row["source_n"]+row["cradle_n"]) > .01:
            raise ValueError("foreign support during wrist return")
    movement = np.subtract(clear[-1]["receiver_rad"], clear[0]["receiver_rad"])
    if np.linalg.norm(movement+[0., 0., 0., 0., 0., math.tau]) > .03:
        raise ValueError("receiver wrist reset incomplete")
    cal, scan = report["calibration"], report["scan"]
    pose = np.asarray(cal["measured_pipe_pose_m"])
    frame = np.asarray(cal["camera_to_scene"])
    path = report["station"]["camera_path"]
    if (path != "/World/InspectionBench/Head/Camera" or scan["pipe_path"] != report["fixture"]["block_path"]
            or scan["visual_seam_rotation"] is not True or scan["physical_rotation_verified"] is not False
            or not math.isclose(cal["focal_px"], 65./20.955*960, rel_tol=1e-6)
            or math.dist(pose[:3, 3], clear[-1]["center_m"]) > 1e-8
            or math.dist(pose[:3, 1], clear[-1]["axis"]) > 1e-8):
        raise ValueError("inspection calibration or pipe identity mismatch")
    _match(_calibrate(frame, pose, cal["focal_px"], path), cal, "calibration")
    measured = replay_scan(scan, cal, directory, strips=strips)
    if abs(measured["gap_deg"]-report["synthetic_gap_deg"]) > 2.:
        raise ValueError("optical control mismatch")
    order = decision(scan, report["part_id"])
    _match(order, report["decision"], "decision")
    _match({order["rack"]: order["part_id"]}, report["occupancy"], "occupancy")
    return order


def replay(report, directory, *, strips=False):
    if report["status"] != "PASSED_SIMULATED_PRODUCTION_LINE" or report["errors"] != []:
        raise ValueError("line did not complete")
    feed, route = SupplyRoute(), InspectionRoute()
    sections = _schedule(report, feed, route)
    _feedback(report["samples"])
    mobile = seated_center(report["deck"]["height_m"])
    _tube(report, mobile)
    _match(feed.audit(report["survey"]), report["supply_route"], "inbound route")
    _carrier(report, route, mobile)
    for i, row in enumerate(sections["SUPPLY"]):
        if i+1 == len(sections["SUPPLY"]) or sections["SUPPLY"][i+1]["phase"] != row["phase"]:
            inbound = feed.check(sections["SUPPLY"][:i+1], mobile, DT)
    _match(verify_result(inbound), report["supply"], "supply")
    pickup = FeedingAudit(DT, mobile, trace.TARGET, pipe_transfer.TRAVEL_Z)
    _match(_transfer(sections["LOAD"], pickup), report["loading"], "loading")
    _match(_tools(sections), report["coupling"], "coupling")
    welded = _welding(report, sections["TRACE"])
    _match(welded, report["welding"], "welding")
    _match(_delivery(sections["DELIVER"]), report["delivery"], "delivery")
    order = _vision(report, sections["CLEAR"], directory, strips)
    rack = order["rack"]
    dispatch = FeedingAudit(DT, sort_transfer.SEAT, RACKS[rack], sort_transfer.TRAVEL_Z, BASE, rack)
    sorted_pipe = _transfer(sections["SORT"], dispatch)
    _match(sorted_pipe, report["sorting"], "sorting")
    return dict(part_id=report["part_id"], verified_steps=len(report["samples"]),
                physics_time_s=report["physics"]["explicit_physics_time_sec"],
                weld_sweep_deg=welded["sweep_deg"], verified_sectors=len(report["scan"]["observations"]),
                sensor_input="strips" if strips else "full RGB", gap_deg=report["scan"]["gap_deg"],
                score=order["score"], verdict=order["verdict"], occupancy=report["occupancy"],
                final_position_error_mm=1000*sorted_pipe["final_position_error_m"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--strips", action="store_true", help="use the saved seven-row crops and closure exposure")
    args = parser.parse_args()
    with args.report.open(encoding="utf8") as stream:
        saved = json.load(stream)
    print(json.dumps(replay(saved, args.report.with_suffix(".rgb"), strips=args.strips), indent=2, allow_nan=False))
