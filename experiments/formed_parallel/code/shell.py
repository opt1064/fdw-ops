"""Extrude the incremental solution along the neutral generator. All USD units SI."""
import numpy as np
import math, hashlib
from pxr import Gf,UsdGeom,UsdPhysics,Vt

BLANK=(.032,.32,.43)
EDGE=(.011,.067,.102)
FACE=(.46,.71,.78)
def profile(row,c):
    p=np.asarray(row['xy'],float)
    half=np.array(row['theta'])
    a=np.r_[0.,(half[:-1]+half[1:])*.5,half[-1]]
    n=np.stack((np.sin(a),-np.cos(a)),axis=1)
    both=lambda v:np.concatenate((v[:0:-1]*[-1.,1.],v))
    return both(p),both(n)

def section(row,c):
    x,n=profile(row,c)
    out,inside=x+n*c['t']*.5,x-n*c['t']*.5
    def points(q,y):return np.column_stack((q[:,0],np.full(len(q),y),q[:,1]))
    y=c['width']*.5
    return np.concatenate([points(out,-y),points(out,y),points(inside,y),points(inside,-y)])*.001

def topology(c):
    n=2*c['n']+1
    faces,colors=[],[]
    for k in range(4):
        for i in range(n-1):
            a,b=k*n+i,((k+1)%4)*n+i
            faces.extend([a,b,b+1,a+1])
            colors.append((EDGE if i in (0,n-2) else BLANK) if k%2==0 else FACE)
    faces.extend([0,3*n,2*n,n,n-1,2*n-1,3*n-1,4*n-1])
    colors.extend([EDGE,EDGE])
    return faces,colors

def write_points(m,v):
    m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype=np.float32)))
    m.GetExtentAttr().Set([Gf.Vec3f(*v.min(0)),Gf.Vec3f(*v.max(0))])

def style(m,v,c):
    f,color=topology(c)
    m.CreateSubdivisionSchemeAttr().Set('none')
    m.CreateDoubleSidedAttr().Set(True)
    m.CreateFaceVertexCountsAttr().Set([4]*len(color))
    m.CreateFaceVertexIndicesAttr().Set(f)
    pv=m.CreateDisplayColorPrimvar('uniform')
    pv.SetInterpolation('uniform')
    pv.Set(Vt.Vec3fArray.FromNumpy(np.array(color,dtype=np.float32)))
    write_points(m,v)

def digest(v):
    return hashlib.sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest()

def handoff(stage,f,c,last):
    from roll import gate
    shell=UsdGeom.Mesh.Get(stage,f['block_path'])
    v=section(last,c)
    style(shell,v,c)
    mass=f['mass_kg']
    x,n=profile(last,c)
    # Integrate uniform segment masses analytically along length, thickness and chord.
    a,b=x[:-1]*.001,x[1:]*.001
    mid=(a+b)*.5
    com=mid.mean(0)
    t=(b-a)/np.linalg.norm(b-a,axis=1)[:,None]
    norm=t[:,::-1]*[1.,-1.]
    x2,z2=((mid-com)**2+(b-a)**2/12+(c['t']*.001*norm)**2/12).mean(0)
    y2=(c['width']*.001)**2/12
    I=mass*np.array([z2+y2,x2+z2,x2+y2])
    m=UsdPhysics.MassAPI(shell.GetPrim())
    m.GetCenterOfMassAttr().Set(Gf.Vec3f(com[0],0.,com[1]))
    m.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*I))
    adj=np.max(abs(v[:,0])-v[:,2])-math.sqrt(2)*.0525
    f.update(profile_sha256=digest(v),com_m=[float(com[0]),0.,float(com[1])],diagonal_inertia_kgm2=I.tolist(),
             measured_profile_points=len(v),thickness_mm=c['t'],length_mm=c['width'])
    if abs(adj)>.003 or abs(com[0])>1.e-7 or min(I)<=0:raise ValueError('fixture registration or inertia')
    return [0.,0.,float(adj)]
