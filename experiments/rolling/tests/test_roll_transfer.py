"""Synthetic fixtures exercise rejection paths. No Isaac simulation here."""
from pathlib import Path
import math
import tempfile
import unittest
from unittest.mock import patch
import sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/"code"),str(here.parents[2])]
import transfer
from audit_transfer import verify, LABELS


def sample():
    rows=[]
    dock=np.array([-1.08,0.,-.095])
    route=transfer.feed.SupplyRoute()
    for name,d in route.durations.items():
        count=round(d/transfer.DT)
        for j in range(1,count+1):
            u=j/count
            x,y,t=route.sample(name,u)
            c=[x-24.31,y-10.10,float(dock[2])]
            f=transfer.feed.fork_center(dock,name,u).tolist()
            p=f if f[2]>c[2] else c
            a,b=math.cos(t),math.sin(t)
            m=[[a,-b,0,p[0]],[b,a,0,p[1]],[0,0,1,p[2]],[0,0,0,1]]
            n=len(rows)+1
            rows.append(dict(step=n,time_s=n*transfer.DT,phase=name,u=u,
                center_m=p,body_pose=m,axis=[-b,a,0.],cradle_m=c,yaw_rad=t,infeed_m=f,
                infeed_n=([14.]*4 if p is f else [0.]*4),
                cradle_n=([14.]*4 if p is c else [0.]*4),
                other_n=0.,pads_n=[0.,0.],axis_error_deg=0.,roll_deg=0.,callbacks=n))
    report=transfer.certify(rows,dock,3.94)
    report.update(physics=dict(physics_step_backend="direct_physx_simulate_fetch",
                              completed_physics_steps=len(rows),manual_step_failed=False),
                  measured_mass_kg=3.94,dt_s=transfer.DT,mobile_seat_m=dock.tolist(),
                  shell_start_m=rows[0]["center_m"],recorded_steps=len(rows),
                  fixture=dict(block_path="/World/TUBE_01",mass_kg=3.94,
                      support_paths=["/World/Infeed/"+v for v in LABELS],
                      target_support_paths=["/World/Carrier/Cradle/"+v for v in LABELS],
                      pipe_attachment=False,pipe_pose_writes_during_test=False),
                  shell_pose_writes_during_physics=0)
    return report,rows


class TransferAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report,cls.rows=sample()

    def test_valid_synthetic(self):
        r=verify(self.report,self.rows)
        self.assertTrue(r["verified"])
        self.assertEqual(r["steps"],5196)
        self.assertAlmostEqual(r["route_length_m"],15.38,places=4)
        self.assertAlmostEqual(r["final_amr_N"],56.,places=6)

    def test_corrupt_motion_interlocks(self):
        for i,delta in ((243,dict(infeed_n=[0.]*4)),(361,dict(other_n=1.)),
                        (1300,dict(center_m=[0,0,0])),(3040,dict(cradle_n=[1.,1.,0.,0.])),
                        (5195,dict(yaw_rad=.1)),(1100,dict(phase='SUPPLY_DOCK'))):
            rows=self.rows.copy()
            rows[i]=dict(rows[i],**delta)
            with self.subTest(i=i),self.assertRaises(ValueError):
                verify(self.report,rows)

    def test_mass_is_rechecked(self):
        for k,v in (("measured_mass_kg",.25),("mass_kg",1.),("shell_pose_writes_during_physics",1)):
            with self.subTest(name=k),self.assertRaises(ValueError):
                verify(dict(self.report,**{k:v}),self.rows)
        with self.assertRaises(ValueError):
            transfer.certify(self.rows,self.report["mobile_seat_m"],10.)

    def test_missing_steps_and_invalid_pose(self):
        for rows in (self.rows[:-1],[dict(self.rows[0],body_pose=np.zeros((4,4)).tolist())]+self.rows[1:]):
            with self.assertRaises(ValueError):
                transfer.certify(rows,self.report["mobile_seat_m"],3.94)

    def test_measured_impulses_are_cleared_each_step(self):
        from types import SimpleNamespace
        fixture=dict(self.report["fixture"],support_path="/World/Infeed",
                     target_support_path="/World/Carrier/Cradle",meters_per_unit=1.,
                     kilograms_per_unit=1.)
        see=transfer.ContactEvidence(fixture,["/__NoLeftJaw","/__NoRightJaw"],7,
                                     transfer.DT,lambda p:p,3)
        for path in fixture["support_paths"]+fixture["target_support_paths"]+["/World/Unexpected"]:
            h=SimpleNamespace(stage_id=7,type=1,collider0=fixture["block_path"],collider1=path,
                              contact_data_offset=0,num_contact_data=1)
            d=SimpleNamespace(normal=(0.,0.,1.),impulse=(0.,0.,.1),separation=-.00002)
            see.callback([h],[d])
        self.assertIsNone(see.error)
        self.assertTrue(all(v==12. for v in see.support_forces.values()))
        self.assertEqual(see.unexpected_force_n,12.)
        see.begin_step()
        self.assertEqual(max(see.support_forces.values()),0.)
        self.assertEqual(see.unexpected_force_n,0.)

    def test_scene_authoring_only(self):
        try:
            from pxr import Usd,UsdGeom,UsdPhysics
        except ImportError as exc:
            self.skipTest(str(exc))
        from fdw_sim.visualization.scene_builder import SceneBuilder
        stage=Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdPhysics.SetStageKilogramsPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,'Z')
        UsdGeom.Xform.Define(stage,'/World')

        def constructor(self,config):
            UsdGeom.Xform.Define(stage,config.root_prim_path)

        def configure(stage,f):
            return np.array([0.,0.,.0001])

        with patch.object(SceneBuilder,'__init__',constructor), \
                patch.object(SceneBuilder,'add_amr_usd',return_value=True), \
                patch.object(SceneBuilder,'get_amr_deck',return_value=dict(height_m=.355,centered_radius_m=.25)), \
                tempfile.TemporaryDirectory() as temp:
            r=transfer.TransferRig(stage,Path(temp),3.94,configure)
            self.assertAlmostEqual(r.start[2]-r.fork_center[2],.0006)
            self.assertAlmostEqual(UsdPhysics.MassAPI(r.prim).GetMassAttr().Get(),3.94,places=5)
            self.assertFalse(UsdPhysics.RigidBodyAPI(r.prim).GetKinematicEnabledAttr().Get())
            self.assertEqual(len(r.fixture["target_support_paths"]),4)
            self.assertEqual(len(r.fixture["support_paths"]),4)


if __name__=="__main__":
    unittest.main()
