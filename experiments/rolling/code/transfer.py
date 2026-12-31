"""One roll-formed shell. The only PhysX drives are the supply fork and AMR.

All translations use the existing production line's robot-local origin. The
viewer's image clock must never step physics. The forming solver is upstream.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from fdw_sim.visualization import line_supply as feed
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M
from fdw_sim.visualization.pipe_lift import build_experiment
from fdw_sim.visualization.inspection_transfer import build_carrier
from fdw_sim.visualization.physical_grasp_test import ContactEvidence
from fdw_sim.visualization.gripper_motion_test import ManualPhysxStepper, ensure_physx_attachment
from fdw_sim.visualization.weld_trace import body_pose
from fdw_sim.visualization.robot_model_export import _usd_rigid_matrix

DT = 1./120.
BODY = "/World/TUBE_01"
SCENE = "/World/RollTransferScene"
COLS = ("step", "time_s", "phase", "u", "x_m", "y_m", "z_m", "fork_front_N", "fork_rear_N",
        "amr_front_N", "amr_rear_N", "other_n", "yaw_rad", "axis_error_deg", "roll_deg")


def _emit(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2,
                               default=lambda v: v.tolist())+"\n", encoding="utf8")


def certify(rows, mobile_seat, mass, dt=DT):
    """Retain upstream trajectory checks and add tests for the loaded fixture.

    Report *sums of normal force magnitudes*. Inclined V-block rails are
    not vertical load cells. No assumption that their sum equals weight.
    """
    if not math.isfinite(mass) or mass <= 0.:
        raise ValueError("invalid measured mass")
    route = feed.SupplyRoute()
    if len(rows) != sum(round(s/dt) for s in route.durations.values()):
        raise ValueError("missing transfer steps")
    if any(r["step"] != n or abs(r["time_s"]-n*dt)>1.e-9 for n,r in enumerate(rows,1)):
        raise ValueError("out of order transfer feedback")
    summary = route.check(rows, np.asarray(mobile_seat), dt)
    if summary["status"] != "PASSED_SIMULATED_SUPPLY":
        raise ValueError("incomplete transfer")
    for row in rows:
        m = np.asarray(row["body_pose"],float)
        if (m.shape != (4,4) or not np.isfinite(m).all()
                or not np.allclose(m[-1],[0.,0.,0.,1.])
                or np.linalg.norm(m[:3,:3].T@m[:3,:3]-np.eye(3)) > 1.e-5
                or np.linalg.det(m[:3,:3]) < .99999
                or math.dist(m[:3,3],row["center_m"])>1.e-8
                or math.dist(m[:3,1],row["axis"])>1.e-8):
            raise ValueError("invalid shell pose feedback")
    a,b = (np.array([r[key] for r in rows]).reshape(-1,2,2).sum(axis=2)
           for key in ("infeed_n","cradle_n"))
    n = math.ceil(.1/dt)
    if (min(a[n:2*n].min(), b[-n:].min()) < .01
            or max(b[n:2*n].max(), a[-n:].max()) > .01):
        raise ValueError("not on independent saddles")
    loads = (a+b).sum(axis=1)
    avg = np.convolve(loads[n:],np.ones(n)/n,mode="valid")
    if np.min(avg) < .8*mass*9.81:
        raise ValueError("insufficient normal support relative to current shell weight")
    j = int(np.argmax(np.min(b,axis=1)>.01))
    k = int(np.flatnonzero(np.max(a,axis=1)>.01)[-1])
    if not all(rows[i]["phase"]=="INFEED_LOWER" for i in (j,k)):
        raise ValueError("unexpected transfer contact timing")
    roll = [math.degrees(math.atan2(float(np.dot([math.cos(r["yaw_rad"]),math.sin(r["yaw_rad"]),0.],
                  np.array(r["body_pose"])[:3,2])),r["body_pose"][2][2])) for r in rows]
    return dict(summary, mass_kg=mass, first_both_amr_s=rows[j]["time_s"],
                last_fork_contact_s=rows[k]["time_s"], max_abs_roll_deg=max(map(abs,roll)),
                final_roll_deg=roll[-1], final_center_m=rows[-1]["center_m"],
                min_100ms_normal_sum_N=float(avg.min()), final_fork_normal_N=float(a[-1].sum()),
                final_amr_front_N=float(b[-1,0]), final_amr_rear_N=float(b[-1,1]),
                peak_other_N=max(r["other_n"] for r in rows), distance_m=sum(
                    math.dist(x,y) for x,y in zip(route.waypoints,route.waypoints[1:])))


class TransferRig:
    """Author the supports first. All subsequent writes target only the two drives or render-only props."""

    def __init__(self, stage, out, mass_kg, configure):
        from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
        self.stage, self.out, self.mass = stage, Path(out), float(mass_kg)
        self.out.mkdir(parents=True,exist_ok=True)
        if not 0.<self.mass<math.inf or UsdGeom.GetStageUpAxis(stage)!="Z":
            raise ValueError("expected positive finite mass and Z-up stage")
        # Existing synthetic test builder accepts only a lightweight placeholder.
        # Set actual mass and inertia *before* the first simulation initialization.
        f = self.fixture = build_experiment(stage,np.zeros(3),.25,with_cradle=False,block_path=BODY)
        self.meters,kg = f["meters_per_unit"], f["kilograms_per_unit"]
        material = UsdShade.Material.Get(stage,"/World/TestMaterial")
        self.mobile_seat,self.deck,self.cradle,self.show = build_carrier(stage,material)
        self.feeder = feed.build_infeed(stage,material,self.mobile_seat,f,self.show)
        self.fork_center = np.asarray(self.feeder["initial_fork_m"],float)
        f.update(support_path=self.feeder["body_path"],support_paths=self.feeder["support_paths"],
                 target_support_path=self.cradle["root_path"],target_support_paths=self.cradle["support_paths"])
        self.prim = prim = stage.GetPrimAtPath(BODY)
        inertia = UsdPhysics.MassAPI(prim)
        inertia.GetMassAttr().Set(self.mass/kg)
        diag=inertia.GetDiagonalInertiaAttr()
        diag.Set(diag.Get()*(self.mass/f["mass_kg"]))
        f.update(mass_kg=self.mass)
        f.pop("robot_gravity_disabled")
        adjust = configure(stage,f)
        delta = np.asarray([0.,0.,0.] if adjust is None else adjust,float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("invalid registration correction")
        self.start = self.fork_center+[0.,0.,f["initial_clearance_m"]]+delta
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*self.start)/self.meters)
        if (UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
                or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                or not math.isclose(inertia.GetMassAttr().Get()*kg,self.mass,rel_tol=1.e-5)):
            raise ValueError("expected free shell with the specified physical mass")
        self.report = dict(status="IN_PROGRESS", errors=[], fixture=f, feeder=self.feeder, cradle=self.cradle,
            mobile_seat_m=self.mobile_seat.tolist(), shell_start_m=self.start.tolist(),
            registration_delta_m=delta.tolist(), mass_kg=self.mass, dt_s=DT, wheel_physics=False,
            gravity_m_s2=9.81, shell_pose_writes_during_physics=0,
            scope="Single free shell on powered V fork and prescribed MiR100 trajectory. Normal contact impulses.")
        self.used = False

    def _initialize(self):
        from pxr import PhysicsSchemaTools, UsdPhysics
        import omni.usd
        import omni.kit.app
        import omni.timeline
        import omni.physics.tensors
        import omni.physx
        from isaacsim.core.api import World
        from omni.physx.bindings._physx import ContactEventType

        self.ctx = omni.usd.get_context()
        if self.ctx.get_stage() != self.stage:
            raise ValueError("not the active Isaac stage")
        world = self.world = World(stage_units_in_meters=self.meters, physics_dt=DT,
                                    rendering_dt=DT, physics_prim_path=SCENE)
        world.get_physics_context().set_gravity(-9.81)
        world.reset()
        world.pause()
        # Mirror the validated standalone gripper boot. Only create tensor
        # views after the last play/step/pause transition.
        world.play()
        world.step(render=True)
        world.pause()
        omni.kit.app.get_app().update()
        interface = self.interface = omni.physx.get_physx_simulation_interface()
        stage_id = self.ctx.get_stage_id()
        self.report["attachment"] = ensure_physx_attachment(interface,stage_id)
        omni.physx.get_physx_interface().set_simulation_layer(self.stage.GetRootLayer().identifier)
        self.stage.SetEditTarget(self.stage.GetRootLayer())
        self.view = omni.physics.tensors.create_simulation_view("numpy")
        self.view.set_subspace_roots("/")
        body = self.view.create_rigid_body_view
        self.pipe,self.fork,self.carrier = body(BODY),body(self.feeder["body_path"]),body("/World/Carrier")
        if any(v.count!=1 for v in (self.pipe,self.fork,self.carrier)):
            raise ValueError("missing shell, fork or mobile carrier simulation body")
        live = self.pipe.get_masses().flat[0]*self.fixture["kilograms_per_unit"]
        if not math.isclose(float(live),self.mass,rel_tol=1.e-4):
            raise ValueError("live mass mismatch")
        self.report["measured_mass_kg"]=float(live)
        self.report["initial_live_pose"]=body_pose(self.pipe.get_transforms()[0],self.meters).tolist()
        gravity = UsdPhysics.Scene.Get(self.stage,SCENE).GetGravityMagnitudeAttr().Get()
        if not math.isclose(self.meters*gravity,9.81,abs_tol=.001):
            raise ValueError("invalid gravity")
        self.contacts = ContactEvidence(self.fixture,["/__NoLeftJaw","/__NoRightJaw"],stage_id,DT,
                                       PhysicsSchemaTools.intToSdfPath,ContactEventType.CONTACT_LOST)
        self.subscription = interface.subscribe_contact_report_events(self.contacts.callback)
        if self.subscription is None:
            raise RuntimeError("failed to subscribe to PhysX contact data")
        self.stepper = ManualPhysxStepper(interface,
            lambda: omni.physx.get_physx_interface().update_transformations(False,True),
            lambda:None,omni.timeline.get_timeline_interface().is_playing,stage_id=stage_id,dt=DT)

    def _step(self,phase,u,goal):
        x,y,yaw=goal
        xyz=np.array([x-PIPE_BASE_XYZ_M[0],y-PIPE_BASE_XYZ_M[1],self.mobile_seat[2]])
        command=np.array([[*(xyz/self.meters),0.,0.,math.sin(yaw/2.),math.cos(yaw/2.)]],np.float32)
        self.carrier.set_kinematic_targets(command,np.array([0],np.int32))
        feed.command_infeed(self.fork,self.mobile_seat,phase,u,self.meters)
        self.contacts.begin_step()
        self.stepper.step()
        # The original ContactEvidence.read() has a 50 N aggregate limit for a
        # light gripper specimen. Use the same per-point callback, preserve
        # its geometry checks, and audit this shell against its own weight.
        if self.contacts.error:
            raise RuntimeError(self.contacts.error)
        loads = list(self.contacts.support_forces.values())
        if len(loads)!=8 or not np.isfinite(loads).all() or min(loads)<0:
            raise RuntimeError("invalid contact force channels")
        p,c,f=(body_pose(v.get_transforms()[0],self.meters) for v in (self.pipe,self.carrier,self.fork))
        theta=math.atan2(c[1,0],c[0,0])
        direction=np.array([-math.sin(theta),math.cos(theta),0.])
        axis=math.degrees(math.acos(np.clip(p[:3,1]@direction,-1.,1.)))
        roll=math.degrees(math.atan2(c[:3,0]@p[:3,2],c[:3,2]@p[:3,2]))
        self.show(c)
        feed.show_infeed(self.stage,f[:3,3])
        return dict(step=self.stepper.steps,time_s=self.stepper.steps*DT,phase=phase,u=u,
                    center_m=p[:3,3].tolist(),axis=p[:3,1].tolist(),body_pose=p.tolist(),
                    cradle_m=c[:3,3].tolist(),yaw_rad=theta,infeed_m=f[:3,3].tolist(),
                    infeed_n=loads[:4],cradle_n=loads[4:],other_n=self.contacts.unexpected_force_n,
                    pads_n=[self.contacts.forces["left"],self.contacts.forces["right"]],
                    axis_error_deg=axis,roll_deg=roll,callbacks=self.contacts.callbacks)

    def run(self, callback=None):
        from pxr import UsdGeom
        if self.used:
            raise RuntimeError("the same transfer rig cannot be replayed in place")
        self.used=True
        route=feed.SupplyRoute()
        rows=[]
        raw=self.out/"transfer.jsonl"
        path=self.out/"transfer.json"
        if any(p.exists() for p in (raw,path,self.out/"transfer.csv")):
            raise FileExistsError("use a fresh transfer output directory")
        try:
            self._initialize()
            with raw.open("x",encoding="utf8",buffering=1) as stream, (self.out/"transfer.csv").open(
                      "x",newline="",encoding="utf8",buffering=1) as fp:
                table=csv.writer(fp)
                table.writerow(COLS)
                for phase,duration in route.durations.items():
                    print("[TRANSFER]",phase,"step",self.stepper.steps,flush=True)
                    count=round(duration/DT)
                    for i in range(1,count+1):
                        u=i/count
                        r=self._step(phase,u,route.sample(phase,u))
                        rows.append(r)
                        stream.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
                        a,b=r["infeed_n"],r["cradle_n"]
                        table.writerow([r["step"],r["time_s"],phase,u,*r["center_m"],
                                        sum(a[:2]),sum(a[2:]),sum(b[:2]),sum(b[2:]),r["other_n"],
                                        r["yaw_rad"],r["axis_error_deg"],r["roll_deg"]])
                        if r["other_n"]>.01:
                            raise ValueError("unexpected shell contact")
                        if callback is not None:
                            callback(r)
                    route.check(rows,self.mobile_seat,DT)
                    seen=_usd_rigid_matrix(UsdGeom.XformCache(),self.prim,self.meters)
                    if not np.allclose(seen,r["body_pose"],atol=1.e-4,rtol=0.):
                        raise RuntimeError("shell render and live pose differ")
            self.report.update(certify(rows,self.mobile_seat,self.mass))
            return self.report
        except BaseException as exc:
            self.report["status"]="FAILED"
            self.report["errors"]=[f"{type(exc).__name__}: {exc}"]
            raise
        finally:
            if hasattr(self,"stepper"):
                self.report.update(physics=self.stepper.diagnostics())
            if raw.is_file():
                self.report["raw_sha256"]=hashlib.sha256(raw.read_bytes()).hexdigest()
            self.report["recorded_steps"]=len(rows)
            _emit(path,self.report)
            self.subscription=None
