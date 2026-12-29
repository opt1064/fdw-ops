"""Bridge the third sort and the physically separate first-pipe reload."""
import math

import numpy as np
import pytest

from fdw_sim.visualization import inspection_transfer as delivery, multi_motion as motion
from fdw_sim.visualization import parallel_return as bridge, sort_transfer as sort
from fdw_sim.visualization.mounted_arm_motion_test import UsdMountedArmModel
from fdw_sim.visualization.pipe_lift import APPROACH, PIPE_RADIUS_M, TCP_Z_M
from test_pipe_transfer import SOURCE, _model


@pytest.fixture(scope="module")
def plans():
    arm = _model()
    arm.predict = lambda q: UsdMountedArmModel.predict(arm, q)
    _, paths = delivery.plan(arm, SOURCE, sort.SEAT)
    sorts = {name: motion.plan_sort(arm, name) for name in motion.RACKS}
    reload = motion.plan_return(arm, sorts["REWELD"], paths, rework=True)
    return arm, sorts, reload


@pytest.mark.parametrize("slot", ["REJECT", "SHIPPING", "SHIPPING2"])
def test_open_return_above_occupied_racks_joins_wrist_restore(plans, slot):
    arm, sorts, reload = plans
    seek = bridge.seek_reweld(arm, sorts[slot], sorts["REWELD"])
    assert bridge.SEEK_SEC == 12.
    prev = sorts[slot]["RETRACT_OPEN"][-1]
    assert seek(0.)[0] == pytest.approx(prev, abs=1e-6)
    assert seek(2/3)[0] == pytest.approx(sorts["REWELD"]["CARRY"][0], abs=1e-6)
    crown = max(p[2] for p in motion.RACKS.values()) + PIPE_RADIUS_M
    for u in np.linspace(0., 1., round(120*bridge.SEEK_SEC)+1):
        q, jaw = seek(u)
        assert jaw == pytest.approx(math.radians(4))
        assert np.max(abs(q-prev))*120 < .60
        assert np.all((arm.limits[:, 0] <= q) & (q <= arm.limits[:, 1]))
        tcp = arm.predict(q)[1]
        assert tcp[2, 3]-TCP_Z_M-crown > .100
        assert tcp[:3, :3] == pytest.approx(APPROACH, abs=5e-6)
        prev = q
    assert reload[0][0] == "WRIST_RESTORE"
    next_q, next_jaw = reload[0][2](0.)
    assert np.r_[q, jaw] == pytest.approx(np.r_[next_q, next_jaw], abs=1e-6)
    for invalid in [-.001, 1.001, float("nan")]:
        with pytest.raises(ValueError):
            seek(invalid)


def test_wrong_rack_or_unsafe_intermediate_pose_blocks_seek(plans):
    arm, sorts, _ = plans
    final = sorts["REJECT"]
    with pytest.raises(ValueError, match="misses"):
        bridge.seek_reweld(arm, final, sorts["SHIPPING"])
    broken = dict(final, CARRY=final["CARRY"].copy())
    broken["CARRY"][42, 1] += .003
    with pytest.raises(ValueError, match="travel plane"):
        bridge.seek_reweld(arm, broken, sorts["REWELD"])
    broken["CARRY"][42, 1] += math.tau
    with pytest.raises(ValueError, match="discontinuous"):
        bridge.seek_reweld(arm, broken, sorts["REWELD"])
