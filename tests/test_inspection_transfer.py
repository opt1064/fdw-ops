"""Independent checks for the post-weld exchange before the two physical handoffs."""
import numpy as np
import pytest

from fdw_sim.visualization import inspection_transfer as trial
from fdw_sim.visualization.inspection_evidence import InspectionEvidence
from test_inspection_evidence import measurements, DT, SOURCE, TARGET


def prior_weld():
    pose = np.eye(4)
    pose[:3, 3] = trial.TARGET
    return dict(status="PASSED_SIMULATED_WELD_TRACE", passed_phases=7, errors=[],
                simulated_weld_trace_verified=True, sweep_deg=360., target_m=trial.TARGET,
                fixture=dict(mass_kg=.25), flange_to_tcp=trial.weld.FLANGE_TCP,
                samples=[dict(q_rad=[0.]*6, arc=False, phase="RETRACT", pipe_pose=pose)])


@pytest.mark.parametrize("fault", ["arc", "phase", "rotation", "mass", "joint", "error"])
def test_weld_handoff(fault):
    previous = prior_weld()
    previous_row = previous["samples"][-1]
    trial.validate_weld(previous, np.zeros(6))
    if fault == "arc":
        previous_row["arc"] = True
    if fault == "phase":
        previous_row["phase"] = "WELD"
    if fault == "rotation":
        previous["sweep_deg"] = 180.
    if fault == "mass":
        previous["fixture"]["mass_kg"] = .5
    if fault == "joint":
        previous_row["q_rad"][2] = np.nan
    if fault == "error":
        previous["errors"] = ["failed"]
    with pytest.raises(ValueError):
        trial.validate_weld(previous, np.zeros(6))


def test_camera_can_render_whole_trial_and_switch_exclusive_ownership():
    for phase in trial.durations(33.2):
        state = trial.ownership(phase)
        assert state["gripper_rack"] != state["gripper_flange"]
        assert state["torch_rack"] != state["torch_flange"]
        assert not (state["gripper_flange"] and state["torch_flange"])
        for u in (0., .5, 1.):
            eye, aim = trial.camera(phase, u, trial.TARGET, [.6, .6, .3], np.zeros(3))
            assert np.isfinite(eye).all() and np.linalg.norm((eye-aim)[:2]) > .3


def test_dock_requires_both_contacts_and_verified_ownership():
    row = dict(phase="LOCK_GRIPPER", locks=trial.ownership("LOCK_GRIPPER"),
               seat_gaps_m={"Torch_Front": .0001, "Torch_Rear": .0001})
    for name in ("gripper_mount", "torch_rack", "fk"):
        row[name+"_error_m"] = row[name+"_error_rad"] = .0001
    trial.check_locks(row)
    with pytest.raises(ValueError):
        trial.check_locks(dict(row, locks=trial.ownership("ENGAGE_GRIPPER")))
    row["seat_gaps_m"].pop("Torch_Front")
    with pytest.raises(ValueError):
        trial.check_locks(row)


@pytest.mark.parametrize("bad", [True, False])
def test_departure_requires_released_and_clear_gripper(bad):
    evidence = InspectionEvidence(DT, SOURCE, TARGET)
    for row in measurements():
        if row["phase"] == "TRANSPORT":
            break
        if bad and row["phase"] == "AMR_CLEAR":
            row["pads_n"] = [0., .2]
        evidence.update(row)
    if bad:
        with pytest.raises(ValueError):
            evidence.require_departure()
    else:
        evidence.require_departure()
