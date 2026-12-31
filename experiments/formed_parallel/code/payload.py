"""Closed-loop contact limits and gravitating payload checks for this virtual sheet."""
import math
import numpy as np
from fdw_sim.visualization.physical_grasp_test import ContactEvidence as BaseContact
from fdw_sim.visualization.production_line import FeedingAudit as BaseAudit
from fdw_sim.visualization.pipe_transfer_evidence import PipeTransferEvidence

GAIN = 6.5
CLOSED = 20.


def drive(art, index):
    damp = art.configure_primary_damping(index, 10.)
    v = art._view
    before = np.array(v.get_dof_stiffnesses(), np.float32, copy=True)
    limits = np.array(v.get_dof_max_forces(), copy=True)
    after = before.copy()
    after[0,index] *= GAIN
    v.set_dof_stiffnesses(after, np.array([0], np.int32))
    if not np.allclose(v.get_dof_stiffnesses(), after) or not np.array_equal(v.get_dof_max_forces(),limits):
        raise RuntimeError("gripper gain or torque readback")
    return dict(damping_step=damp, primary_gain_multiplier=GAIN,
                stiffness=after[0].tolist(), primary_limit_Nm=float(limits[0,index]),
                closed_deg=CLOSED, scope="simulator experiment only, torque ceiling unchanged")


def target(jaw):
    return math.radians(4.)+(jaw-math.radians(4.))*((CLOSED-4.)/13.)


class ContactEvidence(BaseContact):
    def read(self):
        if self.error:
            raise RuntimeError(self.error)
        bound = 6 * self.fixture["mass_kg"] * 9.81
        if self.unexpected_force_n > .01 or not all(0 <= x <= bound for x in self.forces.values()):
            raise RuntimeError(f"unplanned contact {self.unexpected_force_n}, loads {self.forces}")
        return {**self.forces, "callbacks":self.callbacks}


class FeedingAudit(BaseAudit):
    def __init__(self,dt,source,target,travel_z,base=None,rack=None,*,mass,radius):
        self.base, self.rack = base, rack
        self.audit = PipeTransferEvidence(dt,mass,radius,.525,source,target,travel_z)

    def before(self,phase):
        super().before(phase)
        if phase == "LIFT":
            hist = np.array(self.audit.data["CLOSE_CONTACT"][-self.audit.window*2:])[:,9:11]
            if hist[-self.audit.window:].min() < .1*self.audit.mass*9.81 or self.audit._min_mean(
                    hist.min(axis=1)) < .1*self.audit.mass*9.81:
                raise ValueError("insufficient bilateral restraint on formed shell")


def verify_shell(stage, fixture, live, meters, phase, step):
    import shell
    from pxr import UsdPhysics,UsdGeom
    mesh = UsdGeom.Mesh.Get(stage,fixture["block_path"])
    mass = float(live.get_masses().flat[0])*fixture["kilograms_per_unit"]
    digest = shell.digest(mesh.GetPointsAttr().Get())
    prim = mesh.GetPrim()
    if (live.count!=1 or not math.isclose(mass,fixture["mass_kg"],rel_tol=1e-5)
            or digest!=fixture["profile_sha256"]
            or UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
            or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            or not np.allclose(np.linalg.norm(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))[:3,:3],axis=1),1,atol=1.e-5)):
        raise ValueError("lost free workpiece, changed geometry or changed mass")
    return dict(phase=phase,step=step,path=str(prim.GetPath()),mass_kg=mass,profile=digest,
                vertices=len(mesh.GetPointsAttr().Get()))


def fit_pads(stage,pads):
    from pxr import Usd,UsdPhysics,UsdShade
    mat = UsdShade.Material.Define(stage, "/World/GripSurface")
    pair = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pair.CreateStaticFrictionAttr(1.25)
    pair.CreateDynamicFrictionAttr(1.1)
    pair.CreateRestitutionAttr(0.)
    paths = []
    for name in pads:
        selected=[]
        for p in Usd.PrimRange(stage.GetPrimAtPath(name)):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                api=UsdShade.MaterialBindingAPI.Apply(p)
                api.Bind(mat, UsdShade.Tokens.strongerThanDescendants,"physics")
                if api.ComputeBoundMaterial("physics")[0].GetPath()!=mat.GetPath():
                    raise ValueError("pad material failed to bind")
                selected.append(str(p.GetPath()))
        if not selected: raise ValueError("no collider at "+name)
        paths.extend(selected)
    return dict(paths=paths,static=1.25,dynamic=1.1,scope="simulated elastomer reference, uncalibrated")


def precision(stage,mount,mount2,fixture):
    from pxr import Sdf
    seen=[]
    for path in [mount['arm_articulation_path'],mount['gripper_root_path'],mount2['arm_articulation_path']]:
        prim=stage.GetPrimAtPath(path)
        kind="Articulation"
        prefix="physx"+kind+":solver"
        prim.AddAppliedSchema('Physx'+kind+'API')
        for mode,count in (('Position',32),('Velocity',4)):
            field = prim.CreateAttribute(prefix+mode+'IterationCount',Sdf.ValueTypeNames.Int)
            field.Set(max(field.Get() or 0,count))
            seen.append([str(field.GetPath()),field.Get()])
    for root in (mount['gripper_root_path'],mount2['gripper_root_path']):
        j=stage.GetPrimAtPath(root+'/right_outer_knuckle_joint')
        attr=j.GetAttribute('physxMimicJoint:rotX:naturalFrequency')
        seen.append([str(attr.GetPath()),attr.Get(),10000.])
        if not attr.Set(10000.): raise ValueError("mimic")
    return seen
