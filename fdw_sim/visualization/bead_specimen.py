"""Visual inspection specimens from a measured, pipe-relative torch trace."""
import math

import numpy as np

from .navigation_geometry import stage_meters_per_unit
from .pipe_fixture import PIPE_LENGTH_M, PIPE_RADIUS_M
from .pipe_lift import WALL_M, tube_mesh
from .weld_effects import _points


# Centre and size of the deliberately omitted patch, in material degrees.
# These controls affect the rendered mesh only. They are not grading inputs.
_GAPS = {"baseline": (0., 0.), "short_gap": (117., 11.), "long_gap": (260., 36.)}


def _surface(prior):
    """Transform each arc sample with its own measured workpiece pose."""
    if (prior["status"] != "PASSED_SIMULATED_WELD_TRACE" or prior["errors"] != []
            or prior["simulated_weld_trace_verified"] is not True):
        raise ValueError("a successful weld trace is required")
    rows = [r for r in prior["samples"] if r["arc"] is True]
    n = len(rows)
    if n < 360 or any(r["phase"] != "WELD" for r in rows):
        raise ValueError("incomplete circumferential weld observations")

    def series(key, shape):
        values = np.array([r[key] for r in rows], dtype=float)
        if values.shape != (n, *shape) or not np.isfinite(values).all():
            raise ValueError(f"invalid {key}")
        return values

    pose = series("pipe_pose", (4, 4))
    inverse = pose[:, :3, :3].transpose(0, 2, 1)
    local = np.einsum("nij,nj->ni", inverse, series("surface_m", (3,))-pose[:, :3, 3])
    normal = np.einsum("nij,nj->ni", inverse, series("normal", (3,)))
    angle = np.unwrap(np.arctan2(local[:, 0], local[:, 2]))
    radial = local.copy()
    radial[:, 1] = 0.
    if (not np.allclose(radial, normal*PIPE_RADIUS_M, atol=1e-6)
            or not np.allclose(np.linalg.norm(normal, axis=1), 1., atol=1e-5)
            or np.max(abs(local[:, 1])) > .002
            or abs(angle[-1]-angle[0]-math.tau) > math.radians(.1)
            or np.any(np.diff(angle) <= 0.) or np.max(np.diff(angle)) > math.radians(1.1)):
        raise ValueError("invalid radius, axis or angular coverage in weld observations")
    return local, normal, angle


def _ring(prior, case):
    centers, normals, angle = _surface(prior)
    # Close the ring once even when the final sample slightly overlaps the start.
    count = int(np.searchsorted(angle, angle[0]+math.tau-1e-8))
    a = angle[:count]
    u = np.linspace(-1., 1., 9)
    # Crown and periodic ripples are simulated appearance, not weld metrology.
    ripple = np.cos(120*a[:, None]+1.4*u**2)
    thickness = (.00175+.00015*ripple)*(1.-u**2)-.00018
    xyz = centers[:count, None, :] + normals[:count, None, :]*thickness[:, :, None]
    xyz[:, :, 1] += .0036*u
    mid = np.rad2deg((a+np.r_[a[1:], a[0]+math.tau])/2)
    where, width = _GAPS[case]
    present = np.abs((mid-where+180.) % 360.-180.) >= width/2
    k = np.arange(count)[present]
    i = k[:, None]*len(u)+np.arange(len(u)-1)
    j = ((k+1) % count)[:, None]*len(u)+np.arange(len(u)-1)
    faces = np.stack([i, j, j+1, i+1], axis=-1)
    return xyz, faces.ravel().tolist(), len(angle)


def _mesh(stage, path, meters, points, indices, color, emission, metallic, roughness):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    mesh = UsdGeom.Mesh.Define(stage, path)
    _points(mesh, np.asarray(points)/meters)
    mesh.CreateFaceVertexCountsAttr([4]*(len(indices)//4))
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    material = UsdShade.Material.Define(stage, path+"Finish")
    shader = UsdShade.Shader.Define(stage, path+"Finish/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


class _Specimen:
    def __init__(self, rotation, metadata):
        self._rotation = rotation
        self.metadata = metadata

    def set_angle(self, deg):
        """Rotate the displayed specimen around its world -X axis."""
        if not math.isfinite(deg) or not self._rotation.Set(float(deg)):
            raise ValueError("invalid optical inspection rotation")


def build_specimen(stage, root, prior, center_m, case):
    """Author only visual geometry. The inspection angle is prescribed."""
    from pxr import Gf, Sdf, UsdGeom

    root = str(root)
    center = np.asarray(center_m, dtype=float)
    if (not Sdf.Path(root).IsAbsoluteRootOrPrimPath() or not Sdf.Path(root).IsAbsolutePath()
            or root == "/" or stage.GetPrimAtPath(root) or UsdGeom.GetStageUpAxis(stage) != "Z"
            or center.shape != (3,) or not np.isfinite(center).all() or case not in _GAPS):
        raise ValueError("expected a new prim path, a Z-up stage, finite centre and known specimen")
    meters = stage_meters_per_unit(stage)
    bead, faces, samples = _ring(prior, case)
    specimen = UsdGeom.Xform.Define(stage, root)
    specimen.SetResetXformStack(True)
    specimen.AddTranslateOp().Set(Gf.Vec3d(*center)/meters)
    specimen.AddRotateZOp().Set(90.)
    rotation = specimen.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble)
    rotation.Set(0.)
    tube, quads = tube_mesh(PIPE_RADIUS_M, PIPE_LENGTH_M, WALL_M, n=256)
    _mesh(stage, root+"/Tube", meters, tube, quads, (.025, .19, .26), (0., 0., 0.), .32, .47)
    _mesh(stage, root+"/Bead", meters, bead, faces, (.79, .26, .035), (.12, .028, .002), .28, .42)
    location, width = _GAPS[case]
    return _Specimen(rotation, dict(root_path=root, center_m=center.tolist(), pipe_axis=[-1., 0., 0.],
                                    radius_m=PIPE_RADIUS_M, length_m=PIPE_LENGTH_M, wall_m=WALL_M,
                                    arc_samples=samples, case=case, synthetic_gap_deg=width,
                                    synthetic_gap_center_deg=location if width else None,
                                    prescribed_rotation=True, physical_rotation_verified=False))
