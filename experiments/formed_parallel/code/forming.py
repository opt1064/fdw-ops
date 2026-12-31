"""Render solved wrapping increments in the line before the first PhysX step."""
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import UsdGeom, UsdPhysics

from cell import Station, smooth
from roll import gate, metrics
from shell import section, digest


def world_vertices(mesh, scale):
    # Gf matrices transform row vectors. Include the actual authored hierarchy.
    matrix = np.asarray(mesh.ComputeLocalToWorldTransform(0.))
    vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    return scale * (vertices @ matrix[:3, :3] + matrix[3, :3])


class FormingCell:
    """One sheet, one fork and one free body. Display time is not a press cycle estimate."""

    duration_s = 27.6

    def __init__(self, stage, feeders, fixtures, output_dir):
        if len(feeders) != 1 or len(fixtures) != 1 or stage.GetPrimAtPath('/World/RollFormer'):
            raise ValueError('one unoccupied forming cell required')
        f, feeder = fixtures[0], feeders[0]
        self.scale = UsdGeom.GetStageMetersPerUnit(stage)
        if (not math.isclose(self.scale, 1., abs_tol=1.e-6)
                or UsdGeom.GetStageUpAxis(stage) != 'Z'):
            raise ValueError('forming line expects metre units and Z up')
        source = (Path(output_dir) / 'bend.json').read_bytes()
        data = json.loads(source)
        c, self.steps = data['config'], data['steps']
        s = metrics(c, self.steps)
        gate(s)
        for key, v in s.items():
            if not math.isclose(v, data['summary'][key], abs_tol=1.e-6):
                raise ValueError('inconsistent forming result ' + key)
        blank = section(self.steps[-1], c)
        if (f['block_path'] != '/World/TUBE_01' or
                feeder.get('block_path', f['block_path']) != f['block_path'] or
                blank.shape != (964, 3) or digest(blank) != f['profile_sha256']):
            raise ValueError('wrong shell or fork')
        self.body = UsdGeom.Mesh.Get(stage, f['block_path'])
        prim = self.body.GetPrim()
        mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get() * UsdPhysics.GetStageKilogramsPerUnit(stage)
        if (not math.isclose(mass, s['mass_kg'], rel_tol=1.e-6) or
                not math.isclose(f['mass_kg'], s['mass_kg'], rel_tol=1.e-6) or
                UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() or
                not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() or
                digest(self.body.GetPointsAttr().Get()) != digest(blank)):
            raise ValueError('expected free body with released mass and profile')
        self.base = np.asarray(prim.GetAttribute('xformOp:translate').Get()) * self.scale
        correction = np.max(abs(blank[:, 0]) - blank[:, 2]) - math.sqrt(2.) * .0525
        expected = np.array(feeder['initial_fork_m']) + [0., 0., correction + f['initial_clearance_m']]
        if not np.allclose(expected, self.base, atol=1.e-6, rtol=0.):
            raise ValueError('released sheet and fork are not registered')
        self.station = Station(stage, SimpleNamespace(start=self.base, prim=prim, fixture=f),
                               c, self.steps)
        self.first = next(i for i, step in enumerate(self.steps) if step['phase'] == 'BEND')
        self.last = max(i for i, step in enumerate(self.steps) if step['phase'] == 'BEND')
        self.u = 0.
        self.info = dict(model='symmetric elastoplastic section, normal contact, free springback',
                         duration_s=self.duration_s, display_clock_only=True,
                         parts=[f['block_path']], centers_m=[self.base.tolist()],
                         axis=[0, 1, 0], seam_normal=[0, 0, 1],
                         length_mm=c['width'], width_mm=c['length'], wall_mm=c['t'],
                         fitted_od_mm=s['fitted_od_mm'], neutral_gap_mm=s['residual_gap_mm'],
                         inner_gap_mm=s['residual_inner_gap_mm'], outer_gap_mm=s['residual_outer_gap_mm'],
                         mass_kg=s['mass_kg'], profile_sha256=digest(blank),
                         bend_sha256=hashlib.sha256(source).hexdigest(),
                         steps=len(self.steps), sheet_fem_verified=False,
                         roller_contact_model='frictionless section penalty contact',
                         extraction_and_lowering='prescribed', physics_pose_writes=0)

    def next_plate(self,stage,f,pipe):
        """Reuse this machine only after its previous shell left and the empty fork arrived."""
        if self.u!=1. or f['profile_sha256']!=self.info['profile_sha256']:
            raise ValueError('release current blank first')
        prim=stage.GetPrimAtPath(f['block_path'])
        if not int(pipe.get_disable_simulations()[0,0]):
            raise ValueError('stock already simulated')
        self.body=UsdGeom.Mesh(prim)
        self.station.body=UsdGeom.Imageable(prim)
        self.station.rig.prim=prim
        self.station.rig.fixture=f
        self.station.sheet.MakeVisible()
        self.u=0.
        self.info=dict(self.info,parts=[f['block_path']],display_clock_only=False)
        self.info.pop('continuity',None)

    def camera(self, u):
        t = u * self.duration_s
        center = self.base + [0., 0., self.station.height]
        if t < 1.5:
            a = smooth(t/1.5)
            eye = np.array([-.46, -.90, .37])*(1-a) + np.array([-.15, -.91, .155])*a
            return center + eye, center + [0., -.096, -.026]
        if t < 17.5:
            a = (t-1.5)/16.
            side = smooth((a-.10)/.48)
            zoom = smooth((a-.34)/.58)
            angle = smooth((a-.68)/.32)
            return (center+[-.15+.15*side-.235*angle, -.91+.295*zoom, .155-.147*side+.182*angle],
                    center+[0., -.096-.092*zoom, -.026+.046*side-.012*zoom])
        if t < 20.5:
            a = smooth((t-17.5)/3.)
            return center+[-.235+.12*a, -.615+.095*a, .19+.055*a], center+[0., -.188, .008+.025*a]
        if t < 23.5:
            a = smooth((t-20.5)/3.)
            return center+[-.79-.26*a, -.75+.43*a, .46], center+[0., .19*a, .012]
        p = center-[0., 0., self.station.height*smooth((t-23.5)/3.)]
        return p+[-.80, -.60, .30], p+[0., 0., -.06]

    def update(self, u, pipe=None):
        if not self.u <= u <= 1. or self.u == 1.:
            raise ValueError('invalid forming clock')
        self.u = float(u)
        t = self.u*self.duration_s
        end = len(self.steps)-1
        if t < 1.5:
            phase, i = 'SHEET', min(self.first-1, round(t*self.first/1.5))
        elif t < 17.5:
            phase, i = 'BEND', self.first + round((self.last-self.first)*(t-1.5)/16.)
        elif t < 20.5:
            phase = 'UNLOAD'
            i = self.last + max(1, round((end-self.last)*(t-17.5)/3.))
        else:
            phase = 'EXTRACT' if t < 23.5 else 'LOWER_TO_FORK' if t < 26.5 else 'HANDOFF'
            i = end
        row = self.steps[i]
        down = smooth((t-23.5)/3.)
        self.station.update(row, out=smooth((t-20.5)/3.), down=down, clear=smooth((t-26.5)/1.1))
        if u == 1.:
            sheet = world_vertices(self.station.sheet, self.scale)
            if pipe is None:
                body=world_vertices(self.body,self.scale)
            else:
                import flow
                from axial_path import body_pose
                pose=body_pose(flow.release(pipe,self.base,self.scale),self.scale)
                body=np.asarray(self.body.GetPointsAttr().Get(),float) @ pose[:3,:3].T + pose[:3,3]
                self.info.update(activation="one initial spawn at the free profile before first simulated step",
                                 initial_transforms_written=1)
            delta = float(np.linalg.norm(sheet-body, axis=1).max())
            if not delta <= 1.e-6:
                raise ValueError('world-space discontinuity at handoff')
            link = self.station.reveal()
            link['max_world_discontinuity_m'] = delta
            self.info['continuity'] = link
        return dict(phase=phase, u=self.u, time_s=t, bend_index=i,
                    opening_mm=row['gap_mm'], load_n=row['load_n'],
                    plastic_pct=row['plastic_pct'], lift_mm=(1.-down)*self.station.height*1000,
                    handoff=u == 1.)
