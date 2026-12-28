"""Optical station. The carrier turns in place for a repeatable appearance scan."""
import math

import numpy as np

from .inspection_bench import build_inspection_bench, SEAT_WORLD_M
from .pipe_fixture import PIPE_RADIUS_M
from .bead_specimen import build_specimen, _mesh

SIZE = (960, 540)
OVERVIEW = (960, 540)
CASES = ("baseline", "short_gap", "long_gap")


def _index_band(stage, root, angle):
    """Printed cylindrical code, clear of the seam. It denotes angle only."""
    # Local +Y points along the pipe to camera right. Each of 180 sectors
    # carries two contrast references and eight bits encoding the sector.
    for white in (True, False):
        points, faces = [], []
        for i in range(180):
            for j, bit in enumerate([1, 0]+[(i >> k) & 1 for k in range(8)]):
                if bit != white:
                    continue
                start = len(points)
                for side, edge in ((0, -1), (1, -1), (1, 1), (0, 1)):
                    theta = angle + math.radians(edge-2*i)
                    r = PIPE_RADIUS_M+.00035
                    points.append([r*math.sin(theta), .047+(j+side)*.007, r*math.cos(theta)])
                faces.extend(range(start, start+4))
        light = (.82, .84, .86) if white else (.003, .006, .008)
        _mesh(stage, root+("/Light" if white else "/Dark"), 1., points, faces, light,
              (.14, .14, .14) if white else (0., 0., 0.), .0, .85)


class Station:
    def __init__(self, stage, prior, offset):
        from pxr import Gf, UsdGeom, UsdLux
        from .scene_builder import SceneBuilder, SceneConfig
        from .robot_model_export import _usd_rigid_matrix

        self.stage = stage
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        scene = SceneBuilder(SceneConfig(root_prim_path="/World/Room", add_default_lighting=False))
        scene.add_ground_plane(size=25., center=(0., 0., -SEAT_WORLD_M[2]))
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(520.)
        sun = UsdLux.DistantLight.Define(stage, "/World/Key")
        sun.CreateIntensityAttr(1100.)
        sun.CreateAngleAttr(3.)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(24., -32., 15.))
        station = build_inspection_bench(stage, np.array(SEAT_WORLD_M), None)
        self.camera = station["camera_path"]
        cam = UsdGeom.Camera.Get(stage, self.camera)
        cam.GetFocalLengthAttr().Set(65.)
        cam.GetHorizontalApertureAttr().Set(20.955)
        cam.GetVerticalApertureAttr().Set(20.955*SIZE[1]/SIZE[0])
        frame = _usd_rigid_matrix(UsdGeom.XformCache(), cam.GetPrim(), 1.)
        axis = np.array([-1., 0., 0.])
        if not np.allclose(frame[:3, 0], axis, atol=.0001):
            raise ValueError(f"unexpected camera axis {frame}")
        center = np.asarray(offset, float)
        ray = frame[:3, 3]-center
        angle = math.atan2(ray[1], ray[2])
        local = frame[:3, :3].T @ -ray
        focal_px = float(cam.GetFocalLengthAttr().Get()/cam.GetHorizontalApertureAttr().Get()*SIZE[0])
        self.calibration = dict(size_px=SIZE, focal_px=focal_px, center_camera_m=local.tolist(),
                                axis_angle_deg=math.degrees(angle), camera_to_scene=frame.tolist(),
                                camera_path=self.camera, focal_length_mm=65.)
        self.parts = []
        for i, case in enumerate(CASES):
            root = f"/World/Tube_{i+1}"
            part = build_specimen(stage, root, prior, center, case)
            _index_band(stage, root, angle)
            self.parts.append(part)
        self.select(0)
        self.wide = "/World/StationView"
        view = UsdGeom.Camera.Define(stage, self.wide)
        view.CreateFocalLengthAttr(24.)
        view.CreateClippingRangeAttr(Gf.Vec2f(.01, 15.))
        self.view_op = view.AddTransformOp()
        self.move_view(0.)

    def select(self, index):
        from pxr import UsdGeom
        for i, part in enumerate(self.parts):
            root = self.stage.GetPrimAtPath(part.metadata["root_path"])
            UsdGeom.Imageable(root).GetVisibilityAttr().Set("inherited" if i == index else "invisible")
        self.active = self.parts[index]

    def move_view(self, u):
        from pxr import Gf
        a = (1.-math.cos(math.pi*min(u, 1.)))/2
        eye = np.array([-1.15, -1.55, .79])+a*np.array([.79, 1.02, -.58])
        aim = np.array([0., .38, .19])*(1.-a)+np.array([0., .015, .026])*a
        self.view_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim),
                                                 Gf.Vec3d(0, 0, 1)).GetInverse())


class Cameras:
    def __init__(self, station, wide):
        import carb
        import omni.replicator.core as rep
        settings = carb.settings.get_settings()
        settings.set("/rtx/post/motionblur/enabled", False)
        settings.set("/rtx/post/motionblur/exposureFraction", 0.)
        settings.set("/rtx/post/aa/op", 0)
        settings.set("/omni/replicator/captureMotionBlur", False)
        self.rep = rep
        rep.orchestrator.set_capture_on_play(False)
        self.channels = []
        targets = [(station.camera, SIZE, "BeadScan")]
        if wide:
            targets.append((station.wide, OVERVIEW, "BenchView"))
        for path, size, name in targets:
            rp = rep.create.render_product(path, size, name=name)
            rgb = rep.annotators.get("rgb")
            rgb.attach(rp)
            self.channels.append((rp, rgb, size))

    def read(self, settle=2):
        self.rep.orchestrator.step(rt_subframes=settle, delta_time=0., wait_for_render=True)
        frames = []
        for _, rgb, size in self.channels:
            data = rgb.get_data()
            if data.shape[:2] != size[::-1] or data.dtype != np.uint8:
                raise ValueError("bad RGB frame")
            frames.append(data[:, :, :3].copy())
        return frames

    def close(self):
        for rp, rgb, _ in self.channels:
            rgb.detach()
            rp.destroy()
