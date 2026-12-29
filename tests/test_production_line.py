"""Safety of the simulated handoffs, including the two-pad settling regression."""
import math

import numpy as np
import pytest

from fdw_sim.cells.inspection.bead_vision import summarize
from fdw_sim.visualization.inspection_route import InspectionRoute
from fdw_sim.visualization.line_supply import SupplyRoute
from fdw_sim.visualization.production_line import (
    FeedingAudit, build_outputs, decision, sequence, wrist_return,
)
from fdw_sim.visualization.sort_transfer import RACKS, SEAT, TRAVEL_Z


def measured(n):
    samples = [dict(sector=k, gap=k < n, apparent_width_mm=0. if k < n else 6.,
                    width_px=0 if k < n else 22) for k in range(180)]
    return dict(part_id="TUBE_01", closure_sector=0, observations=samples, **summarize(samples))


@pytest.mark.parametrize("n,rack", [(0, "SHIPPING"), (6, "REWELD"), (18, "REJECT")])
def test_same_part_routed_only_by_images(n, rack):
    result = decision(measured(n), "TUBE_01")
    assert result["rack"] == rack
    assert result["release_eligible"] == (n == 0)


@pytest.mark.parametrize("invalid", [dict(closure_sector=3), dict(part_id="TUBE_02"),
                                     dict(score=1.), dict(valid=False), dict(observations=[])])
def test_missing_or_altered_evidence_cannot_select_rack(invalid):
    with pytest.raises(ValueError):
        decision({**measured(18), **invalid}, "TUBE_01")


def test_hold_looks_back_before_last_tenth():
    gate = FeedingAudit(1/120, SEAT, RACKS["SHIPPING"], TRAVEL_Z, np.zeros(3), "SHIPPING")
    rows = np.ones((24, 20))
    rows[:12, 10] = .207695
    gate.audit.data["CLOSE_CONTACT"] = rows
    with pytest.raises(ValueError, match="lift blocked"):
        gate.before("LIFT")
    rows[:, 10] = .8
    gate.before("LIFT")
    rows[-1, 9] = 0.
    with pytest.raises(ValueError, match="lift blocked"):
        gate.before("LIFT")


def test_unwind_and_inspection_precede_dispatch():
    plan = sequence(SupplyRoute(), InspectionRoute())
    phases = [phase for _, phase, _ in plan]
    assert phases[0] == "INFEED_SETTLE"
    assert phases.index("VERIFY_TORCH") < phases.index("WELD") < phases.index("LOCK_GRIPPER")
    assert phases.index("INSPECT_CLEAR") < phases.index("WRIST_RESET") < phases.index("RGB_SCAN")
    assert plan[phases.index("RGB_SCAN")+1][:2] == ("SORT", "APPROACH_OPEN")
    bounds = np.tile([-math.pi*1.25, math.pi*1.25], (6, 1))
    q = np.zeros(6)
    with pytest.raises(ValueError):
        wrist_return(q, bounds)
    q[-1] = math.radians(221.)
    end = wrist_return(q, bounds)
    assert end[-1] == pytest.approx(math.radians(-139.))
    assert q[-1] == pytest.approx(math.radians(221.))


def test_rack_frames_and_contacts():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    racks = build_outputs(stage, None, np.array([10.29, -4.62, 0.]))
    assert set(racks) == set(RACKS)
    for name, data in racks.items():
        assert data["center_stage_m"] == pytest.approx([10.655, -4.62+RACKS[name][0], .1025])
        assert len(data["support_paths"]) == 4
        assert all(stage.GetPrimAtPath(p).HasAPI(UsdPhysics.CollisionAPI) for p in data["support_paths"])
