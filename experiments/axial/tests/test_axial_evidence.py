"""Negative controls for rejecting the former circumferential trajectory."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
import axial_evidence as ev


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.obs = dict(phase='WELD', fixture_rad=0., body_pose=np.eye(4).tolist(),
            tcp_m=[0.,-.25,ev.R+ev.GAP_M], direction=[0.,0.,-1.], target_y_m=-.25,
            source_n=[2.,0.,0.,2.], clamp_n=[2.]*4, pads_n=[0.,0.])

    def test_valid_line(self):
        self.assertAlmostEqual(ev.measure(self.obs)['error_m'],0)

    def test_spin(self):
        with self.assertRaises(ValueError):
            ev.measure(dict(self.obs,fixture_rad=0.001))

    def test_world_crown_instead_of_body_crown(self):
        p=np.eye(4)
        a=.15
        p[0,0]=p[2,2]=np.cos(a)
        p[0,2],p[2,0]=np.sin(a),-np.sin(a)
        with self.assertRaises(ValueError):
            ev.measure(dict(self.obs,body_pose=p.tolist()))

    def test_stationary_center(self):
        with self.assertRaises(ValueError):
            ev.measure(dict(self.obs,tcp_m=[0.,0.,ev.R+ev.GAP_M]))

    def test_loss_of_lock_or_support(self):
        for kwargs in [dict(source_n=[3.,3.,0.,0.]),dict(clamp_n=[0.,2.,2.,2.]),
                       dict(pads_n=[0.,1.])]:
            with self.assertRaises(ValueError):
                ev.measure(dict(self.obs,**kwargs))

    def test_missing_pass(self):
        with self.assertRaises(ValueError):
            ev.summary([],1/120)
