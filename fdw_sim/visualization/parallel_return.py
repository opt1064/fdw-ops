"""Empty receiver move from the final sort to the occupied rework rack."""
import math

import numpy as np

from . import multi_motion as motion, pipe_transfer, sort_transfer as sort
from .pipe_lift import APPROACH, TCP_Z_M


SEEK_SEC = 12.


def seek_reweld(model, last_sort, rework_sort):
    """Retrace the last high carry, then approach the amber rack above the pipes.

    The wrist stays on the sorting branch until plan_return's WRIST_RESTORE.
    Only the arm trajectory is reused. Both legs keep the fingers open.
    """
    back = last_sort["CARRY"][::-1]
    out = rework_sort["CARRY"]
    motion._same(last_sort["RETRACT_OPEN"][-1], back[0])
    motion._same(back[-1], out[0])
    motion._same(out[-1], rework_sort["RETRACT_OPEN"][-1])

    # Check the predicted pose of the virtual pipe centre at each IK knot.
    # The real pipes remain on their racks, 153 mm below this travel plane.
    path = np.vstack((back, out))
    if (not np.all((model.limits[:, 0] <= path) & (path <= model.limits[:, 1]))
            or np.max(np.abs(np.diff(path, axis=0))) > math.radians(1)):
        raise ValueError("discontinuous or out-of-range receiver move")
    for q in path:
        tcp = model.predict(q)[1]
        if (not abs(tcp[2, 3] - TCP_Z_M - sort.TRAVEL_Z) < 2e-6
                or not np.max(np.abs(tcp[:3, :3] - APPROACH)) < 2e-6):
            raise ValueError("open return leaves the overhead travel plane")
    if not np.linalg.norm(tcp[:2, 3] - motion.RACKS["REWELD"][:2]) < 2e-6:
        raise ValueError("open return misses the rework rack")

    def sample(u):
        if not 0. <= u <= 1.:
            raise ValueError("receiver time fraction outside [0, 1]")
        leg, t = (back, u*1.5) if u < 2/3 else (out, u*3-2)
        q, _ = pipe_transfer.command({"CARRY": leg}, "CARRY", t)
        return q, math.radians(4.)

    return sample
