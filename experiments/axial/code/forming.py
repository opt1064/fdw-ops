"""Kinematic sheet-to-shell prelude. The existing PhysX tubes take over at the fork."""
import math
import numpy as np

R=.0525
T=.003
L=.525
NEUTRAL=R-T/2
OPENING=.002
HALF_ANGLE=math.pi-math.asin(OPENING/(2*R))
WIDTH=2*HALF_ANGLE*NEUTRAL
N=160
LIFT=.125
ROOT="/World/RollForming"
STEEL=(.38,.48,.55)
FRAME=(.04,.115,.175)
AMBER=(.99,.39,.045)
WHITE=(.78,.88,.88)
BODY=(.13,.62,.76)
RIM=(.045,.12,.18)
SPLIT=(.006,.012,.017)


def ease(u,a,b):
    x=min(1.,max(0.,(u-a)/(b-a)))
    return x*x*(3.-2.*x)


def point(s,bend,d=0.):
    """Neutral arc material coordinate s; d positive toward the outside."""
    a=bend*s/NEUTRAL
    x=s*np.sinc(a/math.pi)
    z=-NEUTRAL+s*.5*a*np.sinc(a/(2*math.pi))**2
    return x+d*np.sin(a),z-d*np.cos(a)


def blank(bend):
    if not 0.<=bend<=1.:
        raise ValueError("invalid sheet bend")
    s=np.linspace(-WIDTH/2,WIDTH/2,N+1)
    layers=[]
    for d,y in ((T/2,-L/2),(T/2,L/2),(-T/2,L/2),(-T/2,-L/2)):
        x,z=point(s,bend,d)
        layers.append(np.column_stack((x,np.full_like(x,y),z)))
    return np.vstack(layers)


def topology():
    indices=[]
    colors=[]
    for k in range(4):
        for i in range(N):
            a=k*(N+1)+i
            b=((k+1)%4)*(N+1)+i
            indices.extend([a,b,b+1,a+1])
            colors.append(RIM if i<2 or i>=N-2 else (BODY if k%2==0 else WHITE))
    indices.extend([0,3*(N+1),2*(N+1),N+1,N,2*N+1,3*N+2,4*N+3])
    colors.extend([SPLIT,SPLIT])
    return indices,colors


class FormingCell:
    duration_s=12.
    def __init__(self,stage,feeders,fixtures,count=None):
        from pxr import Gf,UsdGeom,Vt
        if count is None:count=len(feeders)
        if not 0<count<=min(len(feeders),len(fixtures)) or stage.GetPrimAtPath(ROOT):
            raise ValueError("invalid sheet bank")
        self.stage=stage
        self.scale=UsdGeom.GetStageMetersPerUnit(stage)
        self.parts=[]
        self.slides=[]
        self.stock=[]
        self.centers=[]
        self.last=0.
        root=UsdGeom.Xform.Define(stage,ROOT)
        root.AddScaleOp().Set(Gf.Vec3f(1./self.scale))
        def box(path,xyz,size,color):
            q=UsdGeom.Cube.Define(stage,ROOT+path)
            q.CreateSizeAttr(1.)
            q.AddTranslateOp().Set(Gf.Vec3d(*xyz))
            q.AddScaleOp().Set(Gf.Vec3f(*size))
            q.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        def roll(path,r,length,color):
            q=UsdGeom.Cylinder.Define(stage,ROOT+path)
            q.CreateAxisAttr("Y")
            q.CreateRadiusAttr(r)
            q.CreateHeightAttr(length)
            q.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            return q.AddTranslateOp()
        faces,colors=topology()
        for i,(feed,fix) in enumerate(zip(feeders[:count],fixtures[:count])):
            p=stage.GetPrimAtPath(fix["block_path"])
            c=np.array(feed["initial_fork_m"],float)+[0,0,fix["initial_clearance_m"]]
            if not p or not np.allclose(np.array(p.GetAttribute("xformOp:translate").Get())*self.scale,c,atol=1.e-5,rtol=0):
                raise ValueError("feeder and formed shell do not share a centre")
            vis=UsdGeom.Imageable(p).CreateVisibilityAttr()
            self.parts.append((vis,vis.Get()))
            vis.Set("invisible")
            self.centers.append(c)
            name="/Station%d"%(i+1)
            xf=UsdGeom.Xform.Define(stage,ROOT+name)
            xf.AddTranslateOp().Set(Gf.Vec3d(*c))
            mesh=UsdGeom.Mesh.Define(stage,ROOT+name+"/Sheet")
            mesh.CreateFaceVertexIndicesAttr(faces)
            mesh.CreateFaceVertexCountsAttr([4]*len(colors))
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateDoubleSidedAttr(True)
            color=mesh.CreateDisplayColorPrimvar("uniform")
            color.Set(Vt.Vec3fArray.FromNumpy(np.array(colors,np.float32)))
            self.stock.append((mesh,mesh.AddTranslateOp(),mesh.CreateVisibilityAttr()))
            box(name+"/Back",(.46,0,.21),(.09,.52,.266),FRAME)
            box(name+"/Panel",(.410,0,.21),(.009,.51,.214),(.025,.31,.32))
            box(name+"/Signal",(.405,0,.29),(.012,.49,.017),AMBER)
            box(name+"/Bridge",(.324,0,.322),(.195,.514,.04),FRAME)
            for j in range(i+1):
                box(name+"/ID%d"%j,(.405,-.17+.049*j,.198),(.012,.028,.084),WHITE)
            for side in (-1,1):
                s=name+("/Left" if side<0 else "/Right")
                arm=UsdGeom.Xform.Define(stage,ROOT+s)
                move=arm.AddTranslateOp()
                spin=arm.AddRotateYOp()
                roll(s+"/Roll",.023,.534,STEEL).Set(Gf.Vec3d(0))
                for j,sign in enumerate((-1,1)):
                    roll(s+"/Hub%d"%j,.025,.016,AMBER).Set(Gf.Vec3d(0,sign*.275,0))
                    roll(s+"/Axle%d"%j,.011,.012,FRAME).Set(Gf.Vec3d(0,sign*.289,0))
                    box(s+"/Index%d"%j,(.016,sign*.284,0),(.011,.003,.004),WHITE)
                pad=roll(name+"/Lift%d"%(side+1),.012,.080,STEEL)
                self.slides.append((side,move,spin,pad))
        self.info=dict(model="prescribed constant neutral arc length, no material solver",
            duration_s=self.duration_s,parts=[x["block_path"] for x in fixtures[:count]],
            centers_m=[x.tolist() for x in self.centers],axis=[0,1,0],seam_normal=[0,0,1],
            length_mm=1000*L,width_mm=1000*WIDTH,wall_mm=T*1000,od_mm=2000*R,
            root_gap_mm=OPENING*1000,neutral_radius_mm=1000*NEUTRAL,
            sheet_fem_verified=False,roller_contact_verified=False,physics_pose_writes=0)
        self.update(0.)

    def camera(self,u):
        # First show all sheets, then frame the two free longitudinal edges.
        close=ease(u,.025,.29)
        reveal=ease(u,.74,.97)
        angle=ease(u,.25,.68)
        high=LIFT*(1.-ease(u,.77,.93))
        p=self.centers[0]+[0.,.025,high-.020+.025*angle]
        wide=np.mean(self.centers,axis=0)+[0.,0.,high-.03]
        eye=wide+[-2.18,-.62,1.72]
        near=p+[-.28-.36*angle,-.86+.48*angle,.415+.14*angle]
        end=p+[-1.42,-1.06,.85]
        return ((1-close)*eye+close*((1-reveal)*near+reveal*end),
                (1-close)*wide+close*p)

    def update(self,u):
        from pxr import Gf,Vt
        u=float(u)
        if not self.last<=u<=1.:
            raise ValueError("invalid forming clock")
        self.last=u
        b=ease(u,.13,.665)
        lift=LIFT*(1.-ease(u,.77,.93))
        open_roll=ease(u,.665,.745)
        placed=u>=.94
        verts=blank(b)
        points=Vt.Vec3fArray.FromNumpy(verts.astype(np.float32))
        bounds=[Gf.Vec3f(*verts.min(axis=0)),Gf.Vec3f(*verts.max(axis=0))]
        for mesh,op,vis in self.stock:
            mesh.GetPointsAttr().Set(points)
            mesh.GetExtentAttr().Set(bounds)
            op.Set(Gf.Vec3d(0,0,lift))
            vis.Set("invisible" if placed else "inherited")
        if placed:
            for vis,old in self.parts:vis.Set(old or "inherited")
        # Balanced outboard rollers bear on the outside of the sheet, then clear it.
        s=.133-.050*b
        x,z=point(s,b,.0245+.032*(1.-ease(u,.035,.13)))
        for side,move,spin,pad in self.slides:
            move.Set(Gf.Vec3d(side*x+.308*ease(u,.746,.915),0,z+LIFT+.135*open_roll))
            spin.Set(side*math.degrees(.12*b/.023))
            pad.Set(Gf.Vec3d(.286*ease(u,.942,.972),side*.183,
                            lift-R-.012-.013*ease(u,.93,.942)+.208*ease(u,.972,1.)))
        phase=("SHEET" if u<.13 else "BEND" if u<.665 else "ROLL_CLEAR" if u<.77
               else "LOWER_TO_FORK" if not placed else "HANDOFF")
        return dict(phase=phase,u=u,time_s=self.duration_s*u,curvature_fraction=b,
            opening_mm=2000*float(verts[N,0]),lift_mm=lift*1000,
            neutral_arc_mm=1000*WIDTH,edge_z_mm=1000*(float(verts[N,2])+lift),
            handoff=placed)
