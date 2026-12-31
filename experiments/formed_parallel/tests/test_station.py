"""OpenUSD integration of the solved section, feed fork and authored rigid mesh."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import unittest
import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent/'code'), str(here.parents[2])]
from fdw_sim.visualization import multi_supply as supply
from fdw_sim.visualization.pipe_lift import build_experiment
from roll import config, solve, metrics


class TestStation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pxr
        except ImportError as e:
            raise unittest.SkipTest(str(e))
        cls.config = config()
        cls.steps = solve(cls.config)
        cls.summary = metrics(cls.config, cls.steps)
        cls.data = json.dumps(dict(config=cls.config, steps=cls.steps, summary=cls.summary)).encode()

    def setUp(self):
        from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, Gf
        import shell
        self.scale = .9999999776482582
        self.seat = np.array([-1.08, 0., -.096])
        stage = self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, self.scale)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, 'Z')
        UsdGeom.Xform.Define(stage, '/World')
        UsdGeom.Xform.Define(stage, '/World/Carrier').AddTranslateOp()
        self.f = build_experiment(stage, np.zeros(3), .25, with_cradle=False,
                                  block_path="/World/TUBE_01")
        mat = UsdShade.Material.Get(stage, '/World/TestMaterial')
        with patch.object(supply, 'COUNT', 1):
            self.feeders = supply.build_infeed(stage, mat, self.seat, [self.f], lambda x: None)
        self.f['mass_kg'] = self.summary['mass_kg']
        self.prim = stage.GetPrimAtPath(self.f['block_path'])
        UsdPhysics.MassAPI(self.prim).GetMassAttr().Set(self.f['mass_kg'])
        delta = shell.handoff(stage, self.f, self.config, self.steps[-1])
        start = np.asarray(self.feeders[0]['initial_fork_m']) + [0., 0., self.f['initial_clearance_m']] + delta
        self.x = self.prim.GetAttribute('xformOp:translate')
        self.x.Set(Gf.Vec3d(*start)/self.scale)

    def operation(self):
        from forming import FormingCell
        with patch.object(Path, 'read_bytes', return_value=self.data):
            return FormingCell(self.stage, self.feeders, [self.f], '.')

    def test_authoring(self):
        from pxr import UsdGeom
        cell = self.operation()
        seen = []
        for j in range(221):
            phase = cell.update(j/220.)
            if phase['phase'] not in seen:
                seen.append(phase['phase'])
            self.assertEqual(phase['handoff'], j == 220)
            self.assertEqual(UsdGeom.Imageable(self.prim).ComputeVisibility() != 'invisible', j == 220)
            self.assertTrue(np.isfinite(cell.camera(j/220.)).all())
        self.assertEqual(seen, ['SHEET', 'BEND', 'UNLOAD', 'EXTRACT', 'LOWER_TO_FORK', 'HANDOFF'])
        link = cell.info['continuity']
        self.assertEqual(link['vertices'], 964)
        self.assertEqual(link['sha256'], self.f['profile_sha256'])
        self.assertLess(link['max_world_discontinuity_m'], 1.e-9)
        self.assertEqual(link['max_point_discontinuity_m'], 0.)
        with self.assertRaises(ValueError):
            cell.update(1.)

    def test_registration_and_mass_guard(self):
        from pxr import Gf, UsdPhysics
        nominal = self.x.Get()
        self.x.Set(nominal + Gf.Vec3d(.001, 0., 0.))
        with self.assertRaisesRegex(ValueError, 'registered'):
            self.operation()
        self.x.Set(nominal)
        UsdPhysics.MassAPI(self.prim).GetMassAttr().Set(.25)
        with self.assertRaisesRegex(ValueError, 'mass'):
            self.operation()

    def test_discontinuity_guard(self):
        from pxr import Gf
        cell = self.operation()
        cell.update(0.)
        self.x.Set(self.x.Get() + Gf.Vec3d(.001, 0., 0.))
        with self.assertRaisesRegex(ValueError, 'world-space'):
            cell.update(1.)

    def test_fork_drive_swept_clearance(self):
        """AABB screen for visible infeed hardware against the retracted press."""
        from pxr import Usd, UsdGeom
        stage = self.stage
        cell = self.operation()
        cell.update(1.)
        def boxes(root):
            cache = UsdGeom.BBoxCache(0., ['default'])
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if prim.GetTypeName() in ('Cube', 'Cylinder'):
                    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    yield str(prim.GetPath()), np.array(box.GetMin()), np.array(box.GetMax())
        press = list(boxes('/World/RollFormer'))
        self.assertGreater(len(press), 20)
        with patch.object(supply, 'COUNT', 1):
            for phase in ('INFEED_EXTEND', 'INFEED_LOWER', 'INFEED_RETRACT'):
                for u in np.linspace(0., 1., 17):
                    targets = supply.fork_centers(self.seat, 0, phase, u)
                    supply.show_infeed(stage, targets)
                    for root in ('/World/InfeedDisplay', '/World/Feeder/Lift'):
                        for path, lo, hi in boxes(root):
                            for part, a, b in press:
                                self.assertTrue(np.any(np.minimum(hi, b) <= np.maximum(lo, a)),
                                                (phase, u, path, part))

    def test_roller_and_lift_clearance(self):
        """Project tool axes onto the support section for every solved load step."""
        from pxr import UsdGeom
        c = self.operation()
        dim = lambda part: np.array(self.stage.GetPrimAtPath(
            '/World/RollFormer/Lift0/'+part).GetAttribute('xformOp:scale').Get())
        half = max(dim('Jaw')[0], dim('Stem')[0])/2.
        radius = UsdGeom.Cylinder.Get(self.stage, '/World/RollFormer/Tools/Right/Barrel').GetRadiusAttr().Get()
        coords = np.asarray([row['roller'] for row in c.steps])*.001
        near = coords[coords[:,1] <= 0.]
        self.assertGreater(float(near[:,0].min()-half-radius), .00049)
        z_top = -c.station.radius-.003-.041+dim('Link')[2]/2.
        self.assertGreater(float(coords[:,1].min()-radius-z_top), .010)
