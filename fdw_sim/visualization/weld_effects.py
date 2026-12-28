"""Viewport-only arc, ballistic spatter and a trace in the measured pipe frame."""
import math

import numpy as np

from .navigation_geometry import stage_meters_per_unit


_ROOT = "/World/WeldEffects"
_GRAVITY = np.array([0., 0., -9.81])


def _frame(x, y, z, center, meters):
    from pxr import Gf
    # Gf matrices multiply row vectors. Inputs are world basis columns.
    return Gf.Matrix4d(*np.column_stack((np.array([x, y, z, center])/meters,
                                         [0., 0., 0., 1.])).ravel().tolist())


def _finish(shape, color, emission, metal=0.):
    from pxr import Gf, UsdShade, Sdf
    stage = shape.GetPrim().GetStage()
    name = _ROOT+"/Finish_"+shape.GetPrim().GetName()
    mat = UsdShade.Material.Define(stage, name)
    shader = UsdShade.Shader.Define(stage, name+"/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.34)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def _points(mesh, xyz):
    from pxr import Vt
    data = np.ascontiguousarray(xyz.reshape(-1, 3), dtype=np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(data))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([data.min(0), data.max(0)])))


class _Sparks:
    """A fixed pool of tapered, hot metal streaks with ballistic world motion."""
    def __init__(self, stage, name, count, color, emission):
        from pxr import UsdGeom
        self.mesh = UsdGeom.Mesh.Define(stage, _ROOT+"/Active/"+name)
        _finish(self.mesh, color, emission)
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(True)
        # Each streak has a four-vertex cross section between a tip and tail.
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
                          [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]])
        self.mesh.CreateFaceVertexCountsAttr([3]*(8*count))
        self.mesh.CreateFaceVertexIndicesAttr((faces+6*np.arange(count)[:, None, None]).ravel().tolist())
        self.life = np.zeros(count)
        self.age = np.zeros(count)
        self.origin = np.zeros((count, 3))
        self.v = np.zeros_like(self.origin)
        self.width = np.zeros(count)
        _points(self.mesh, np.zeros((count*6, 3)))

    def update(self, rng, dt, surface, normal, axis, tangent, meters, ignite):
        self.age += dt
        new = self.age >= self.life
        n = np.count_nonzero(new)
        if n:
            # Independent launch times prevent synchronized bursts.
            self.life[new] = rng.uniform(.055, .145, n)
            self.age[new] = rng.uniform(0., dt, n)
            if ignite:
                self.age[new] = 0.
            phi = rng.uniform(0., 2.*math.pi, n)[:, None]
            v = np.cos(phi)*tangent + np.sin(phi)*axis
            v += rng.uniform(.3, 1.55, (n, 1))*normal
            self.v[new] = v*rng.uniform(.58, 1.48, (n, 1))
            self.origin[new] = surface+.002*normal
            self.width[new] = rng.uniform(.00065, .00135, n)
        t = self.age[:, None]
        head = self.origin+self.v*t+.5*_GRAVITY*t*t
        v = self.v+_GRAVITY*t
        tail = head-v*np.minimum(t, .013)
        center = .8*head+.2*tail
        radius = self.width[:, None]*(1.-.83*t/self.life[:, None])
        x = np.cross(v, normal)
        y = np.cross(x, v)
        x *= radius / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-8)
        y *= radius / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1.e-8)
        _points(self.mesh, np.stack((head, center+x, center+y, center-x, center-y, tail), axis=1)/meters)


class WeldEffects:
    """Author visual geometry only. The trial supplies the arc enable interlock."""
    def __init__(self, stage, dt):
        from pxr import Gf, UsdGeom, UsdLux

        if (not math.isfinite(dt) or not 0. < dt <= .05 or stage.GetPrimAtPath(_ROOT)
                or UsdGeom.GetStageUpAxis(stage) != "Z"):
            raise ValueError("expected a fresh Z-up effects layer and a positive simulation step")
        self.dt = dt
        self.meters = stage_meters_per_unit(stage)
        self.rng = np.random.default_rng(2812)
        self.active = False
        self.bead_count = 0
        self.sections = []
        self.faces = []
        root = UsdGeom.Xform.Define(stage, _ROOT)
        root.SetResetXformStack(True)
        active = UsdGeom.Xform.Define(stage, _ROOT+"/Active")
        self.visible = active.CreateVisibilityAttr("invisible")
        self.sparks = [_Sparks(stage, "Amber", 23, (1., .24, .01), (55., 5., .07)),
                       _Sparks(stage, "Gold", 14, (1., .68, .05), (90., 25., .65))]
        self.ops = []
        for name, rgb, emission in (
                ("Pool", (1., .36, .02), (22., 3.4, .05)),
                ("Plasma", (.04, .57, 1.), (.45, 8., 45.)),
                ("Core", (.91, 1., 1.), (48., 90., 100.))):
            sphere = UsdGeom.Sphere.Define(stage, _ROOT+"/Active/"+name)
            sphere.CreateRadiusAttr(1.)
            _finish(sphere, rgb, emission)
            self.ops.append(sphere.AddTransformOp())
        light = UsdLux.SphereLight.Define(stage, _ROOT+"/Active/ArcLight")
        light.CreateRadiusAttr(.0035/self.meters)
        light.CreateColorAttr(Gf.Vec3f(.25, .65, 1.))
        self.power = light.CreateIntensityAttr(0.)
        self.position = light.AddTranslateOp()
        self.bead = UsdGeom.Mesh.Define(stage, _ROOT+"/Bead")
        self.bead.CreateSubdivisionSchemeAttr("none")
        self.bead.CreateDoubleSidedAttr(True)
        self.bead.CreateVisibilityAttr("invisible")
        self.pose = self.bead.AddTransformOp()
        _finish(self.bead, (.51, .33, .19), (0., 0., 0.), metal=.68)

    def _deposit(self, local, normal, ignite, *, final=False):
        # Only connect adjacent measured samples within the same arc-on interval.
        distance = np.linalg.norm(local-self.last) if self.sections else math.inf
        if not ignite and distance < (1.e-5 if final else .0012):
            return
        self.last = local
        u = np.linspace(-1., 1., 9)
        height = .00175+.00024*math.cos(self.bead_count*2.5)
        section = (local+(height*(1.-u*u)-.00018)[:, None]*normal
                   +.0036*u[:, None]*np.array([0., 1., 0.]))
        self.sections.append(section/self.meters)
        self.bead_count += 1
        if ignite or distance > .004:
            return
        offset = (self.bead_count-2)*len(u)
        for i in range(offset, offset+len(u)-1):
            self.faces.extend([i, i+1, i+1+len(u), i+len(u)])
        _points(self.bead, np.array(self.sections))
        self.bead.GetFaceVertexCountsAttr().Set([4]*(len(self.faces)//4))
        self.bead.GetFaceVertexIndicesAttr().Set(self.faces)
        self.bead.GetVisibilityAttr().Set("inherited")

    def update(self, tip, surface, normal, pipe_pose, enabled):
        """World inputs in metres. pipe_pose maps pipe-local coordinates to world."""
        from pxr import Gf

        pipe = np.asarray(pipe_pose, dtype=float)
        if pipe.shape != (4, 4) or not np.isfinite(pipe).all():
            raise ValueError("invalid measured pipe pose")
        rotate, center = pipe[:3, :3], pipe[:3, 3]
        self.pose.Set(_frame(*rotate.T, center/self.meters, 1.))
        if not enabled:
            if self.active:
                self.visible.Set("invisible")
                self.power.Set(0.)
                # Preserve the real end of the trace even if it falls between
                # the display mesh samples. Never snap it to the start point.
                self._deposit(*self.endpoint, False, final=True)
                for pool in self.sparks:
                    pool.life.fill(0.)
            self.active = False
            return
        vectors = np.asarray([tip, surface, normal], dtype=float)
        if vectors.shape != (3, 3) or not np.isfinite(vectors).all():
            raise ValueError("invalid measured arc geometry")
        tip, surface, normal = vectors
        if not abs(np.linalg.norm(normal)-1.) < .001:
            raise ValueError("expected a unit outward surface normal")
        axis = rotate[:, 1]
        tangent = np.cross(axis, normal)
        jitter = self.rng.uniform(.84, 1.16)
        arc = tip-surface
        self.ops[0].Set(_frame(.006*tangent, .0045*axis, .0017*normal, surface, self.meters))
        self.ops[1].Set(_frame(.004*jitter*tangent, .0038*jitter*axis, .54*arc,
                               surface+.49*arc, self.meters))
        self.ops[2].Set(_frame(.0024*tangent, .0024*axis, .61*arc,
                               surface+.52*arc, self.meters))
        self.position.Set(Gf.Vec3d(*(surface+.005*normal))/self.meters)
        self.power.Set(115000.*jitter)
        for pool in self.sparks:
            pool.update(self.rng, self.dt, surface, normal, axis, tangent, self.meters, not self.active)
        self.endpoint = rotate.T @ (surface-center), rotate.T @ normal
        self._deposit(*self.endpoint, not self.active)
        if not self.active:
            self.visible.Set("inherited")
        self.active = True
