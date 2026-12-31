"""CPU checks for the geometric forming sequence and its handoff to the fork bank."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT / "code"), str(EXPERIMENT.parents[1])]
import forming as f
from fdw_sim.visualization import multi_supply, pipe_lift

try:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
except ImportError:
    Usd = None


class FormingGeometryTest(unittest.TestCase):
    def test_match_pipe_and_top_root_gap(self):
        self.assertEqual((f.R, f.T, f.L),
                         (pipe_lift.PIPE_RADIUS_M, pipe_lift.WALL_M, pipe_lift.PIPE_LENGTH_M))
        flat = f.blank(0)
        self.assertAlmostEqual(np.ptp(flat[:, 0]), .318499476, places=8)
        self.assertAlmostEqual(np.ptp(flat[:, 2]), .003)
        outer, _, _, inner = f.blank(1).reshape(4, -1, 3)
        for surface, radius in ((outer, .0525), (inner, .0495)):
            np.testing.assert_allclose(np.hypot(surface[:, 0], surface[:, 2]), radius)
            self.assertGreater(surface[0, 2], .99 * radius)
            self.assertAlmostEqual(surface[0, 2], surface[-1, 2])
        np.testing.assert_allclose(outer[[0, -1], 0], [-.001, .001])

    def test_neutral_length_wall_and_straight_edges(self):
        for bend in np.linspace(0., 1., 97):
            front, back, bore_back, bore_front = f.blank(bend).reshape(4, -1, 3)
            for outer, inner in ((front, bore_front), (back, bore_back)):
                np.testing.assert_allclose(np.linalg.norm(outer - inner, axis=1), .003)
                neutral = (outer + inner) / 2
                chords = np.linalg.norm(np.diff(neutral, axis=0), axis=1)
                # The chord approximation is within 21 micrometres even at full curl.
                self.assertAlmostEqual(chords.sum(), f.WIDTH, delta=.000021)
                np.testing.assert_allclose(chords, chords[0])
            np.testing.assert_allclose(back - front, np.tile([0, .525, 0], (f.N+1, 1)))

    def test_watertight_sheet_faces_without_seam_bridge(self):
        indices, colors = f.topology()
        quads = np.reshape(indices, (len(colors), 4))
        edges = Counter((a, b) for q in quads for a, b in zip(q, np.roll(q, -1)))
        self.assertEqual(len(edges), 4 * len(colors))
        for a, b in edges:
            self.assertIn((b, a), edges)
            self.assertLessEqual(abs(a % (f.N+1) - b % (f.N+1)), 1)


@unittest.skipIf(Usd is None, "OpenUSD unavailable")
class FormingStageTest(unittest.TestCase):
    def setUp(self):
        stage = self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.Xform.Define(stage, "/World/Carrier").AddTranslateOp()
        parts = self.parts = [
            pipe_lift.build_experiment(stage, [0, 0, 0], .25, with_cradle=False,
                                       block_path=f"/World/TUBE_{n+1:02}")
            for n in range(3)]
        self.bank = multi_supply.build_infeed(
            stage, UsdShade.Material.Get(stage, "/World/TestMaterial"),
            pipe_lift.seated_center(.354), parts, lambda _: None)

    def test_three_stations_visibility_camera_and_pose(self):
        stage = self.stage
        pipes = [stage.GetPrimAtPath(p["block_path"]) for p in self.parts]
        poses = [UsdGeom.Xformable(p).GetLocalTransformation() for p in pipes]
        cell = f.FormingCell(stage, self.bank, self.parts)
        seams = [UsdGeom.Xform.Define(stage, p["block_path"] + "/AxialJoint") for p in self.parts]
        self.assertEqual(len(cell.stock), 3)
        phases = set()
        for u in np.linspace(0, 1, 97):
            result = cell.update(u)
            phases.add(result["phase"])
            eye, target = cell.camera(u)
            self.assertTrue(np.isfinite([eye, target]).all())
            self.assertGreater(np.linalg.norm((eye - target)[:2]), .5)
            for (mesh, _, _), pipe, old, seam in zip(cell.stock, pipes, poses, seams):
                self.assertEqual(mesh.ComputeVisibility() == "invisible", u >= .94)
                self.assertEqual(seam.ComputeVisibility() == "inherited", u >= .94)
                self.assertEqual(UsdGeom.Xformable(pipe).GetLocalTransformation(), old)
                if u >= .94:
                    self.assertEqual(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), old)
        self.assertEqual(phases, {"SHEET", "BEND", "ROLL_CLEAR", "LOWER_TO_FORK", "HANDOFF"})
        self.assertAlmostEqual(result["opening_mm"], 2.)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(f.ROOT)):
            self.assertFalse(prim.HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertFalse(prim.HasAPI(UsdPhysics.CollisionAPI))
        for _, roller, _, pad in cell.slides:
            # Park the hardware outboard and above the fork and pipe path.
            for op in (roller, pad):
                x, _, z = op.Get()
                self.assertGreater(x, .2)
                self.assertGreater(z, .1)

    def test_invalid_bank_and_clock(self):
        with self.assertRaises(ValueError):
            f.FormingCell(self.stage, self.bank, self.parts, count=4)
        cell = f.FormingCell(self.stage, self.bank, self.parts)
        cell.update(.5)
        for value in (.49, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                cell.update(value)


if __name__ == "__main__":
    unittest.main()
