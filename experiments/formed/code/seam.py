"""Seam registration for a single rolled sheet in its actual mesh frame."""
from dataclasses import dataclass
import hashlib
import numpy as np
from fdw_sim.visualization.pipe_fixture import PIPE_LENGTH_M


@dataclass(frozen=True)
class Joint:
    profile_sha256: str
    x: float
    z: float
    width: float
    slope: float

    def record(self):
        return dict(profile_sha256=self.profile_sha256, joint_midpoint_local_m=[self.x, 0., self.z],
                    outer_opening_mm=self.width*1000., edge_slope=self.slope,
                    length_m=PIPE_LENGTH_M, normal_local=[0., 0., 1.])

    def bead_base(self, x):
        """Interpolate straight outer edges, bridging the open joint at its mouth."""
        return self.z+self.slope*np.maximum(np.abs(x-self.x)-.5*self.width, 0.)


def from_points(vertices, expected_digest):
    # shell.section creates outer near/far and inner far/near boundaries.
    v = np.asarray(vertices, dtype="<f4")
    if (v.ndim != 2 or v.shape[1] != 3 or len(v)%4 or len(v)<52
            or not np.isfinite(v).all() or hashlib.sha256(v.tobytes()).hexdigest()!=expected_digest):
        raise ValueError("rolled workpiece digest or mesh mismatch")
    near, far, inner_far, inner = np.split(v.astype(float),4)
    if (not np.allclose(np.vstack([near,inner])[:,1], -PIPE_LENGTH_M/2, atol=5.e-8, rtol=0.)
            or not np.allclose(np.vstack([far,inner_far])-np.vstack([near,inner]),
                               [0.,PIPE_LENGTH_M,0.], atol=5.e-8, rtol=0.)):
        raise ValueError("not a straight, full-length extruded seam")
    left,right = near[[0,-1]]
    width = right[0]-left[0]
    x,_,z = .5*(left+right)
    if (not 0 < inner[-1,0]-inner[0,0] < width < .007 or abs(x)>1.e-7
            or abs(right[2]-left[2])>1.e-7 or abs(z-near[:,2].max())>1.e-7
            or not .048 < z < .060 or min(z-inner[[0,-1],2]) <= 0.):
        raise ValueError("unregistered, overlapping or uneven plate edges")
    # The two outward normals have equal and opposite lateral components, so
    # local +Z is the physical bisector of their approach directions.
    edges = np.stack([near[1]-left, right-near[-2]])
    if min(-edges[0,0],-edges[1,0]) < 1.e-6:
        raise ValueError("invalid edge tangents")
    slopes = edges[:,2]/edges[:,0]
    if not (abs(slopes.sum())<1.e-5 and -1. < slopes[1] < 0.):
        raise ValueError("unstable seam normal")
    return Joint(expected_digest, float(x), float(z), float(width), float(slopes[1]))


_active = None


def configure_seam(stage, fixture):
    global _active
    _active = None
    from pxr import UsdGeom
    mesh = UsdGeom.Mesh.Get(stage, fixture["block_path"])
    if not mesh or abs(UsdGeom.GetStageMetersPerUnit(stage)-1.) > 1.e-7:
        raise ValueError("expected rolled workpiece in metres")
    _active = from_points(mesh.GetPointsAttr().Get(), fixture["profile_sha256"])
    return _active.record()


def joint():
    if _active is None:
        raise RuntimeError("register the rolled mesh before planning or welding")
    return _active
