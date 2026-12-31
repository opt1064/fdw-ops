"""CPU checks for the longitudinal FANUC trajectory and tool recovery.

Run from the fdw-ops source root with
python -m unittest discover -s experiments/formed/tests -p test_formed_path.py
Set FDW_CRX_USD and FDW_2F_USD to local asset paths for the OpenUSD model check.
"""
import math
import os
from pathlib import Path
import sys
import unittest

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENT / "code"), str(EXPERIMENT.parents[1])]
import axial_path as trace
from pxr import Usd, UsdGeom
import shell
import roll
import seam
import axial_evidence as ev


def setUpModule():
    global vertices, edge
    cfg = roll.config()
    last = roll.solve(cfg)[-1]
    vertices = shell.section(last, cfg)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    mesh = UsdGeom.Mesh.Define(stage, "/Tube")
    shell.style(mesh, vertices, cfg)
    trace.configure_seam(stage, {"block_path":"/Tube", "profile_sha256":shell.digest(vertices)})
    edge = seam.joint()


class RegistrationTest(unittest.TestCase):
    def test_crown_is_not_nominal_radius(self):
        self.assertAlmostEqual(edge.z, .054486029, places=7)
        self.assertAlmostEqual(edge.width,.0028080335, places=7)
        self.assertGreater(abs(edge.z-.0525),.0019)
        np.testing.assert_allclose(edge.bead_base(vertices[:3,0]), vertices[:3,2], atol=1.e-8)
        for body in CLAMP_POSES:
            d = trace.alignment(body)
            np.testing.assert_allclose(d['start_world_m'],
                (body @ [0., -.2625, edge.z, 1.])[:3], atol=1.e-8)
            np.testing.assert_allclose(d['end_world_m'],
                (body @ [0., .2625, edge.z, 1.])[:3], atol=1.e-8)

    def test_cannot_reuse_foreign_or_modified_geometry(self):
        with self.assertRaises(ValueError):
            seam.from_points(vertices, 'wrong')
        for i,j in ((0,2),(241,1),(240,0),(482,2)):
            altered = vertices.copy()
            altered[i,j] += .004
            with self.subTest(i=i), self.assertRaises(ValueError):
                seam.from_points(altered,shell.digest(altered))

    def test_evidence_tracks_rolled_pipe_not_nominal(self):
        for p in CLAMP_POSES:
            def tip(height):
                return (p @ [0.,-.25,height+.005,1.])[:3]
            obs = dict(phase='WELD', fixture_rad=0., body_pose=p,
                       tcp_m=tip(edge.z), direction=-p[:3,2], target_y_m=-.25,
                       source_n=[20.,0.,0.,20.], clamp_n=[3.]*4, pads_n=[0.,0.])
            self.assertLess(ev.measure(obs)['error_m'], 1.e-7)
            for bad in (dict(tcp_m=tip(.0525)),dict(clamp_n=[0.,2.,2.,2.]),
                        dict(source_n=[20.,10.,0.,0.]),dict(fixture_rad=.01)):
                with self.assertRaises(ValueError):
                    ev.measure(dict(obs, **bad))



# First clamped body poses, metres, from the four runs in
# FDW-Plant/plant/parallel_line_20261230_163739_447dfbac.json, cycles[i].weld_samples[0].
# The fourth pass re-seats the first shell with a markedly different roll.
CLAMP_POSES = np.array([
    [[.999251543931, -.000069447866, -.038682646338, .159807440047],
     [.000072128106, .999999995094, .000067892334, .650243267784],
     [.038682641433, -.000070631625, .999251544038, .102609393687],
     [0., 0., 0., 1.]],
    [[.999219207984, -.000063465944, -.039509117528, .159805726413],
     [.000065995404, .999999995856, .000062718046, .650039598717],
     [.039509113384, -.000065276496, .999219208031, .102611330838],
     [0., 0., 0., 1.]],
    [[.999241552401, -.000068002187, -.038939893820, .159806680088],
     [.000070618868, .999999995340, .000065822487, .650069877876],
     [.038939889163, -.000068522455, .999241552547, .102610064240],
     [0., 0., 0., 1.]],
    [[.982474747665, -.000261582151, -.186395551917, .159857701662],
     [.000309019488, .999999926841, .000225443748, .650033638253],
     [.186395479309, -.000279092648, .982474756623, .102496763263],
     [0., 0., 0., 1.]],
])


class GeometryTest(unittest.TestCase):
    def test_seam_follows_both_edges_in_material_frame(self):
        for p in CLAMP_POSES:
            body = trace.workpiece(p)
            inv = np.linalg.inv(p)
            for x in np.linspace(0., 1., 101):
                local = inv @ trace.target(body, "WELD", x)
                np.testing.assert_allclose(local[:3, 3], [0., .525*(x-.5), edge.z+.005], atol=1.e-10)
                np.testing.assert_allclose(local[:3, :3], np.eye(3), atol=1.e-10)
            np.testing.assert_array_equal(p, body)

    def test_phase_boundaries_and_retreat(self):
        for p in CLAMP_POSES:
            for phase, next_phase in zip(trace.PHASES, trace.PHASES[1:]):
                np.testing.assert_allclose(trace.target(p, phase, 1.),
                                           trace.target(p, next_phase, 0.), atol=1.e-10)
            withdrawn = np.linalg.inv(p) @ trace.target(p, "RETRACT", .6)
            np.testing.assert_allclose(withdrawn[:3, 3], [0., .2625, edge.z+.005+.045], atol=1.e-10)
            nominal = trace.target(trace.workpiece(), "RETRACT", 1.)
            np.testing.assert_allclose(trace.target(p, "RETRACT", 1.), nominal, atol=1.e-10)

    def test_rejects_bad_clamp_frames(self):
        moved = trace.workpiece()
        moved[0, 3] += .004
        inverted = trace.workpiece()
        inverted[:3, :3] = np.diag([-1., 1., -1.])
        mirrored = trace.workpiece()
        mirrored[0, 0] = -1.
        wrong_axis = trace.workpiece()
        wrong_axis[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        for body in (np.eye(3), np.full((4, 4), np.nan), moved, inverted, mirrored, wrong_axis):
            with self.assertRaises(ValueError):
                trace.workpiece(body)

    def test_invalid_command_never_interpolates(self):
        for t in (math.nan, -.1, 20.01):
            with self.assertRaises(ValueError):
                trace.command({}, "WELD", t)
        with self.assertRaises(ValueError):
            trace.command({}, "ROTATE", 0.)
        with self.assertRaises(ValueError):
            trace.seam_frame(trace.workpiece(), .263)


class MountedModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fdw_sim.visualization.gripper_mount_test import mount_fanuc_gripper
        from fdw_sim.visualization.mounted_arm_motion_test import UsdMountedArmModel
        folder = EXPERIMENT.parents[2] / ".asset-inspection"
        fanuc = Path(os.getenv("FDW_CRX_USD", folder / "fanuc_root.usd"))
        robotiq = Path(os.getenv("FDW_2F_USD", folder / "robotiq_root.usd"))
        if not fanuc.is_file() or not robotiq.is_file():
            raise unittest.SkipTest("local CRX and Robotiq USD assets required")
        from pxr import Usd, UsdGeom
        stage = Usd.Stage.CreateInMemory()
        stage.GetRootLayer().subLayerPaths.append(robotiq.resolve().as_posix())
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        mount = mount_fanuc_gripper(
            stage, fanuc.resolve().as_posix(),
            dict(base_path="/Robotiq_2F_140/robotiq_base_link", anchor_path="/FixedJoint"))
        cls.model = UsdMountedArmModel(stage, mount)

    def test_five_paths_at_120_hz_and_common_return(self):
        from fdw_sim.visualization import sort_transfer as sort, tool_change
        model = self.model
        q0 = tool_change.plan(model)["LIFT_TORCH"][-1]
        nominal = trace.plan(model)
        _, after = trace.return_plan(model, np.array([-1.08, 0., -.096005280778]), sort.SEAT, nominal)
        leave = after["LEAVE_SEAM"]
        np.testing.assert_allclose(leave[-1], after["OVER_RACK"][0], atol=1.e-4)
        heights = [(model.predict(q)[0] @ trace.FLANGE_TCP)[2, 3] for q in leave]
        self.assertTrue(np.all(np.diff(heights) >= -1.e-6))
        for i, body in enumerate([trace.workpiece(), *CLAMP_POSES]):
            with self.subTest(pose=i):
                paths = trace.plan(model, body) if i else nominal
                inv = np.linalg.inv(body)
                last = q0
                samples = []
                for phase, duration in trace.DURATIONS.items():
                    commands = [trace.command(paths, phase, k/120.)
                                for k in range(round(duration*120)+1)]
                    q = np.array([cmd[0] for cmd in commands])
                    self.assertTrue(all(cmd[1] == cmd[2] == 0. for cmd in commands))
                    self.assertTrue(np.all((q >= model.limits[:, 0]) & (q <= model.limits[:, 1])))
                    np.testing.assert_allclose(q[0], last, atol=1.e-4)
                    self.assertLess(np.max(abs(np.diff(q, axis=0))), math.radians(.3))
                    last = q[-1]
                    if phase == "WELD":
                        for command, _, _, y in commands:
                            tip = inv @ model.predict(command)[0] @ trace.FLANGE_TCP
                            samples.append([*tip[:3, 3], y, *tip[:3, 2]])
                np.testing.assert_allclose(last, leave[0], atol=1.e-4)
                values = np.asarray(samples)
                self.assertEqual(values.shape, (2401, 7))
                desired = values[:, 3]
                np.testing.assert_allclose(desired[[0, -1]], [-.2625, .2625], atol=1.e-10)
                delta = values[:, :3] - np.column_stack([np.zeros(len(values)), desired,
                                                        np.full(len(values), edge.z+.005)])
                self.assertLess(np.linalg.norm(delta, axis=1).max(), 2.e-6)
                self.assertLess(np.linalg.norm(values[:, 4:] - [0., 0., 1.], axis=1).max(), 2.e-6)
                self.assertGreater(np.diff(values[:, 1]).min(), 0.)
                self.assertLess(np.diff(values[:, 1]).max(), .00023)


if __name__ == "__main__":
    unittest.main()
