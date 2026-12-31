"""Run with python -m unittest discover -s experiments/formed/tests -p test_formed_vision.py.

Analytical RGB arrays below are test fixtures only, not production captures.
The OpenUSD tests author and inspect meshes without any GPU or physical robot.
"""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT / "code"), str(EXPERIMENT.parents[1])]
import axial_vision as av
import shell, roll, seam


def setUpModule():
    global cfg, last, vertices, height
    cfg = roll.config()
    last = roll.solve(cfg)[-1]
    vertices = shell.section(last, cfg)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage,.9999999776482582)
    mesh = UsdGeom.Mesh.Define(stage, "/Tube")
    shell.style(mesh, vertices, cfg)
    seam.configure_seam(stage, {"block_path":"/Tube", "profile_sha256":shell.digest(vertices)})
    height = vertices[0,2]

from fdw_sim.visualization.line_camera import _calibrate

try:
    from pxr import Usd, UsdGeom
except ImportError:
    Usd = None


def calibration(roll_deg=6.3):
    # Nominal bench placement and roll range from the archived parallel run.
    a = math.atan2(.93, .4975)
    c, s = math.cos(a), math.sin(a)
    frame = np.array([[-1., 0., 0., 9.74], [0., -c, s, -3.117574929],
                      [0., s, c, .542453196], [0., 0., 0., 1.]])
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    body = np.array([[0., -1., 0., 9.74], [c, 0., -s, -3.94],
                     [s, 0., c, .1025], [0., 0., 0., 1.]])
    result = _calibrate(frame, body, 960.*av.FOCAL_MM/20.955, "/TestCamera")
    result.update(focal_length_mm=av.FOCAL_MM, **seam.joint().record())
    return result


def synthetic_rgb(gap, cal):
    # Inverse projection onto a straight strip with a deliberate gap. No
    # calls to the production projection or classification functions.
    frame = np.array(cal["camera_to_scene"])
    body = np.array(cal["measured_pipe_pose_m"])
    crown = body[:3, 3]+body[:3, 2]*(height+.001)
    depth = (frame[:3, 3]-crown) @ frame[:3, 2]
    scale = cal["focal_px"]/depth
    row = round(269.5-(crown-frame[:3, 3]) @ frame[:3, 1]*scale)
    mm = (np.arange(960)-479.5)/scale*1000.
    mask = (abs(mm) < 262.5) & (abs(mm+90.) >= gap/2.)
    rgb = np.zeros((540, 960, 3), dtype=np.uint8)
    rgb[row-2:row+100, abs(mm) < 262.5] = [44, 137, 161]
    rgb[row-1:row+2, mask] = [230, 161, 51]
    return rgb


class CameraTest(unittest.TestCase):
    def test_full_length_and_classification(self):
        for angle, gap, verdict in ((6.3, 22, "REWORK"), (6., 65, "FAIL"),
                                    (6.1, 0, "PASS"), (14.3, 0, "PASS")):
            cal = calibration(angle)
            rgb = synthetic_rgb(gap, cal)
            row = av.measure(rgb, cal)
            self.assertLessEqual(abs(row["gap_mm"]-gap), 1)
            self.assertGreaterEqual(row["sample_begin_px"][0], 70)
            self.assertLessEqual(row["sample_end_px"][0], 890)
            identity = dict(part_id="unknown", pipe_path="/Test", attempt=1)
            rows = [dict(row, tick=t, **identity) for t in av.SAMPLE_TICKS]
            scan = dict(identity, observations=rows, **av.summarize(rows))
            order = av.decision(scan, "unknown")
            self.assertEqual(order["verdict"], verdict)
            self.assertEqual(order["release_eligible"], verdict == "PASS")
            with self.assertRaises(ValueError):
                av.decision(dict(scan, score=.333), "unknown")
            with self.assertRaises(ValueError):
                av.decision(dict(scan, attempt=2), "unknown")

    def test_invalid_and_clipped_frames(self):
        cal = calibration()
        rgb = synthetic_rgb(22, cal)
        for wrong in (dict(cal, focal_px=2977.8), calibration(29.)):
            with self.assertRaises(ValueError):
                av.measure(rgb, wrong)
        with self.assertRaises(ValueError):
            av.measure(np.zeros_like(rgb), cal)
        with self.assertRaises(ValueError):
            av.measure(rgb[:, :-1], cal)
        rgb[:, 350:550] = 0
        with self.assertRaises(ValueError):
            av.measure(rgb, cal)

    def test_measurement_requires_all_ticks_and_consistency(self):
        rows = [dict(tick=t, gap_mm=0) for t in av.SAMPLE_TICKS]
        with self.assertRaises(ValueError):
            av.summarize(rows[:-1])
        rows[-1]["gap_mm"] = 22
        with self.assertRaises(ValueError):
            av.summarize(rows)


class _TestSensor:
    def __init__(self, stage, path):
        self.gap = 22
        self.calibration = calibration()

    def _enable(self, active):
        self.enabled = active

    def capture(self, app, pose, path, first):
        from PIL import Image
        assert self.enabled
        rgb = synthetic_rgb(self.gap, self.calibration)
        Image.fromarray(rgb).save(path)
        return rgb, self.calibration


@unittest.skipUnless(Usd, "OpenUSD is required for the geometry checks")
class GeometryTest(unittest.TestCase):
    def setUp(self):
        from fdw_sim.visualization.pipe_lift import build_experiment
        self.stage = s = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(s, .9999999776482582)
        UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
        centers = [np.array([0., float(i), 0.]) for i in range(2)]
        fixtures = {p: build_experiment(s, c, .25, with_cradle=False, block_path="/World/"+p)
                    for p, c in zip(("ONE", "TWO"), centers)}
        from pxr import UsdPhysics
        for f in fixtures.values():
            f['mass_kg']=cfg['width']*cfg['t']*cfg['length']*cfg['density']*1.e-9
            UsdPhysics.MassAPI(s.GetPrimAtPath(f['block_path'])).GetMassAttr().Set(f['mass_kg']/f['kilograms_per_unit'])
            shell.handoff(s, f, cfg, last)
            seam.configure_seam(s, f)
        with patch.object(av, "_Camera", _TestSensor):
            self.vision = av.AxialVision(s, fixtures, 1/120, {"ONE": 22, "TWO": 0})

    def test_handoff(self):
        from pxr import UsdPhysics
        coord = "/World/ONE/AxialJoint"
        self.assertFalse(self.stage.GetPrimAtPath(coord+"/Root"))
        self.assertFalse(UsdGeom.Xform.Get(self.stage, coord).GetOrderedXformOps())
        joint = UsdGeom.Mesh.Get(self.stage, coord+"/Bead")
        self.assertEqual(joint.ComputeVisibility(), "invisible")
        self.assertFalse(self.stage.GetPrimAtPath("/World/ONE/VisualSeam"))
        points = np.array(UsdGeom.Mesh.Get(self.stage, "/World/ONE").GetPointsAttr().Get())
        self.assertEqual(shell.digest(points), shell.digest(vertices))
        profile = self.vision.welds["ONE"].profile
        self.assertLess(abs(profile[0,4,2] - height - .0018), .0001)
        self.assertLess(profile[0,-1,2],height)
        self.assertLess(profile[0,0,0],points[0,0])
        self.assertGreater(profile[0,-1,0],points[len(points)//4-1,0])
        pipe = self.stage.GetPrimAtPath("/World/ONE")
        self.assertFalse(UsdPhysics.RigidBodyAPI(pipe).GetKinematicEnabledAttr().Get())
        physics = pipe.GetRelationship("material:binding:physics").GetTargets()
        self.assertEqual([str(path) for path in physics], ["/World/TestMaterial"])
        self.assertFalse(joint.GetPrim().HasAPI(UsdPhysics.CollisionAPI))

    def test_joint_stays_on_rolled_material_and_requires_real_pose(self):
        w = self.vision.start("ONE")
        roll = math.radians(-10.74)
        c, s = math.cos(roll), math.sin(roll)
        pose = np.array([[c, 0., s, .16], [0., 1., 0., .65],
                         [-s, 0., c, .1025], [0., 0., 0., 1.]])
        for y in (-.2625, -.2615, -.2605):
            surface = (pose @ [0., y, height, 1.])[:3]
            tip = (pose @ [0., y, height+.005, 1.])[:3]
            w.update(pose, tip, surface, pose[:3, 2], True)
        np.testing.assert_allclose(w.points[:3, 4, 0], 0.)
        np.testing.assert_allclose(w.points[:3, 4, 1], [-.2625, -.2615, -.2605])
        with self.assertRaises(ValueError):
            w.update(pose, tip, surface, [0., 0., 1.], True)

    @staticmethod
    def step(weld, y):
        weld.update(np.eye(4), [0., y, height+.005], [0., y, height], [0., 0., 1.], True)

    def complete(self, weld):
        for y in np.linspace(-.2625, .2625, 526):
            self.step(weld, y)
        with self.assertRaises(ValueError):
            weld.finish()
        weld.update(np.eye(4), None, None, None, False)
        self.assertFalse(weld.fx.bead.GetFaceVertexIndicesAttr().Get())
        return weld.finish()

    def test_partial_pass_and_invalid_targets(self):
        w = self.vision.start("ONE")
        with self.assertRaises(ValueError):
            self.step(w, .15)
        for y in np.linspace(-.2625, -.1205, 143):
            self.step(w, y)
        self.assertAlmostEqual(w.points[:, :, 1].max(), -.1205)
        self.assertGreaterEqual(w.points[:, :, 2].min(), .052)
        with self.assertRaises(ValueError):
            self.step(w, -.115)
        with self.assertRaises(ValueError):
            self.vision.start("TWO")

    def test_parallel_inspection_and_separate_repair(self):
        w = self.vision.start("ONE")
        a = self.complete(w)
        initial = np.asarray(w.bead.GetPointsAttr().Get()).copy()
        other = self.vision.start("TWO")
        self.step(other, -.2625)
        with TemporaryDirectory() as tmp:
            d = Path(tmp)/"scan"
            pose = self.vision.camera.calibration["measured_pipe_pose_m"]
            for tick in range(1, 3601):
                scan = self.vision.scan_tick(None, pose, "ONE", d, tick)
                self.assertEqual(scan is None, tick != 3600)
            self.assertTrue(other.fx.active)
            result = av.replay_scan(scan, d)
            self.assertEqual(result["verdict"], "REWORK")
            scan["observations"][0]["rgb_sha256"] = "invalid"
            with self.assertRaises(ValueError):
                av.replay_scan(scan, d)
        self.complete(other)
        with self.assertRaises(ValueError):
            self.vision.start("ONE", dict(result, part_id="TWO"))
        repair = self.vision.start("ONE", result)
        b = self.complete(repair)
        self.assertTrue(b["retained_original_bead"])
        self.assertFalse((w.mask & repair.mask).any())
        self.assertEqual(a["bead_sections"]+b["bead_sections"], 525)
        np.testing.assert_array_equal(initial, np.asarray(w.bead.GetPointsAttr().Get()))
        with TemporaryDirectory() as tmp:
            self.vision.camera.gap = 0
            self.vision.camera.calibration = calibration(14.3)
            pose = self.vision.camera.calibration["measured_pipe_pose_m"]
            for tick in range(1, 3601):
                scan = self.vision.scan_tick(None, pose, "ONE", tmp, tick)
            self.assertEqual(scan["attempt"], 2)
            self.assertEqual(av.replay_scan(scan, tmp)["verdict"], "PASS")
            with self.assertRaises(ValueError):
                self.vision.start("ONE", result)


if __name__ == "__main__":
    unittest.main()
