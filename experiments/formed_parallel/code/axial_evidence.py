"""Longitudinal seam in measured pipe-local coordinates. No spindle or virtual roll."""
import math
from itertools import groupby
import numpy as np
from fdw_sim.visualization.pipe_fixture import PIPE_LENGTH_M as L
from seam import joint
from fdw_sim.visualization.weld_evidence import GAP_M, PHASES
from fdw_sim.visualization.weld_trace import body_pose,observe_tip,DURATIONS,profile

def measure(row):
    m=np.asarray(row['body_pose'],float)
    x=np.array([row['tcp_m'],row['direction']],float)
    y=row['target_y_m']
    if (m.shape!=(4,4) or x.shape!=(2,3) or not np.isfinite(x).all()
        or not np.isfinite(m).all() or not -L/2-1e-9<=y<=L/2+1e-9 or row['fixture_rad']!=0.
        or not np.allclose(m[3],[0,0,0,1]) or not np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1.e-5)
        or np.linalg.det(m[:3,:3])<.9999 or m[1,1]<math.cos(math.radians(1.))
        or abs(np.linalg.norm(x[1])-1.)>.0001):
        raise ValueError('bad pipe or tip transform, or nonzero rotary command')
    rot,p=m[:3,:3],m[:3,3]
    v=rot.T@(x[0]-p)
    normal=rot[:,2]
    edge=joint()
    gap=float(v[2]-edge.z)
    lateral=float(v[0]-edge.x)
    tilt=math.degrees(math.atan2(np.linalg.norm(np.cross(x[1],normal)),-x[1]@normal))
    error=np.linalg.norm(v-[edge.x,y,edge.z+GAP_M])
    if not (abs(gap-GAP_M)<=.001 and abs(lateral)<.001 and tilt<3 and error<.002):
        raise ValueError(f'axial path error mm={error*1e3:.4f} gap mm={gap*1e3:.4f} tilt deg={tilt:.3f} local={v}')
    rails=row['source_n']
    if not (len(rails)==len(row['clamp_n'])==4 and min(row['clamp_n'])>=1.
            and min(sum(rails[:2]),sum(rails[2:]))>=.01 and max(row['pads_n'])<=.01):
        raise ValueError('arc interlock: loss of support, clamp or clearance')
    return dict(y_m=float(v[1]),cross_m=lateral,gap_m=gap,tilt_deg=tilt,error_m=float(error),
                surface_m=(p+rot@[edge.x,v[1],edge.z]).tolist(),normal=normal.tolist())

def summary(rows,dt):
    expected=[(s,round(DURATIONS[s]/dt))for s in PHASES]
    if [(s,len(list(v)))for s,v in groupby(rows,key=lambda r:r['phase'])]!=expected:
        raise ValueError('wrong torch motion phase order')
    if any(r['arc']!=(r['phase']=='WELD') or r['fixture_rad']!=0. for r in rows):
        raise ValueError('arc timing or rotation mismatch')
    on=[r for r in rows if r['arc']]
    a=[measure(r) for r in on]
    y=np.array([r['y_m']for r in a])
    targets=np.array([r['target_y_m'] for r in on])
    ref=np.array([profile(i*dt)[0]*L-L/2 for i in range(1,len(a)+1)])
    if np.max(abs(targets-ref))>1.e-7:
        raise ValueError('wrong axial command')
    if max(abs(y[0]+L/2),abs(y[-1]-L/2))>.001 or np.min(np.diff(y))<-.00005 or np.max(np.diff(y))>.001:
        raise ValueError(f'longitudinal weld incomplete {y[0]}..{y[-1]}')
    normals=np.array([r['normal']for r in a])
    drift=np.linalg.norm(normals-normals[0],axis=1).max()
    if drift>.01:raise ValueError('pipe rolled during arc')
    return dict(seam=joint().record(),path='axial butt joint',arc_samples=len(y),stroke_mm=float((y[-1]-y[0])*1000),
                start_mm=float(y[0]*1000),end_mm=float(y[-1]*1000),
                min_gap_mm=1000*min(r['gap_m']for r in a),max_gap_mm=1000*max(r['gap_m']for r in a),
                max_cross_mm=1000*max(abs(r['cross_m'])for r in a),max_error_mm=1000*max(r['error_m']for r in a),
                max_tilt_deg=max(r['tilt_deg']for r in a),max_step_mm=float(np.diff(y).max()*1000),
                max_normal_drift_deg=math.degrees(2*math.asin(.5*drift)),prescribed_rotation=False,
                max_fk_tcp_error_mm=1000*max(r['fk_tcp_error_m']for r in rows))

class Pass:
    def __init__(self,visual,dt):
        self.visual,self.dt=visual,dt
        self.rows=[]
    def update(self,phase,spin,y,model,q,locks,pipe,torch,feedback):
        body=body_pose(pipe.get_transforms()[0],locks.meters)
        tool=body_pose(torch.get_transforms()[0],locks.meters)
        r=observe_tip(model,q,feedback,tool)
        r.update(phase=phase,body_pose=body.tolist(),q_rad=q.tolist(),time_s=(len(self.rows)+1)*self.dt,
                 fixture_rad=float(spin),target_y_m=float(y),arc=phase=='WELD',
                 **{k:feedback[k] for k in ('clamp_n','source_n','pads_n','locks')})
        if r['arc']:
            r.update(measure(r))
            self.visual.update(body,r['tcp_m'],r['surface_m'],r['normal'],True)
        else:
            self.visual.update(body,None,None,None,False)
        self.rows.append(r)
    def finish(self):
        result=summary(self.rows,self.dt)
        result.update(self.visual.finish())
        return result

def validate(cycles,occupancy):
    if len(cycles)!=4 or len(occupancy)!=3 or set(occupancy.values())!={'TUBE_01','TUBE_02','TUBE_03'} or 'REWELD' in occupancy:
        raise ValueError('incomplete production')
    for i,c in enumerate(cycles):
        part=c['part_id']
        d=c['decision']
        rack={'PASS':'SHIPPING','FAIL':'REJECT','REWORK':'REWELD'}.get(d['verdict'])
        if (part!=('TUBE_01','TUBE_02','TUBE_03','TUBE_01')[i] or c['attempt']!=(2 if i==3 else 1)
            or any(e['part_id']!=part or e['attempt']!=c['attempt'] or e['pipe_path']!=c['pipe_path'] for e in (d,c['scan']))
            or c['pipe_path']!=c['welding']['pipe_path'] or c['welding']['seam']!=joint().record()
            or rack!=d['rack'] or d['release_eligible']!=(rack=='SHIPPING')
            or (c['slot']!=rack and not (rack=='SHIPPING' and c['slot']=='SHIPPING2'))
            or d['valid'] is not True or (i and occupancy.get(c['slot'])!=part)):
            raise ValueError('pipe, attempt or evidence mismatch')
    if (not cycles[0].get('rework_pickup') or not cycles[3]['welding']['retained_original_bead']
        or cycles[0]['decision']['verdict']!='REWORK' or cycles[0]['pipe_path']!=cycles[3]['pipe_path']):
        raise ValueError('lost rework identity')
