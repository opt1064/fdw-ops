"""USD roll-forming station. Scene lighting and cameras belong to the line."""
import math
import numpy as np
from pxr import Gf, UsdGeom
from shell import section,style,write_points,digest

NIGHT=(.019,.045,.078)
BLUE=(.032,.17,.24)
STEEL=(.205,.258,.314)
INSET=(.073,.093,.123)
GOLD=(.97,.285,.02)
EDGE=(.69,.77,.83)
MINT=(.03,.63,.52)
def vec(v):return Gf.Vec3d(*map(float,v))
def smooth(u):
    x=np.clip(float(u),0.,1.)
    return x*x*(3.-2*x)
def tint(obj,color):
    obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])

class Station:
    def __init__(self,stage,rig,c,h):
        self.base=rig.start.copy()
        self.height=.168
        self.c=c
        self.rig=rig
        G=UsdGeom
        root='/World/RollFormer'
        G.Xform.Define(stage,root).AddTranslateOp().Set(vec(self.base/UsdGeom.GetStageMetersPerUnit(stage)))
        def group(p,xyz=(0,0,0)):
            f=G.Xform.Define(stage,root+p)
            tr=f.AddTranslateOp()
            tr.Set(vec(xyz))
            return f,tr
        def box(name,xyz,dims,col):
            obj=G.Cube.Define(stage,root+name)
            obj.CreateSizeAttr(1.)
            obj.AddTranslateOp().Set(vec(xyz))
            obj.AddScaleOp().Set(Gf.Vec3f(*dims))
            tint(obj,col)
            return obj
        def drum(name,xyz,r,w,col):
            obj=G.Cylinder.Define(stage,root+name)
            obj.CreateAxisAttr('Y')
            obj.CreateRadiusAttr(float(r))
            obj.CreateHeightAttr(float(w))
            obj.AddTranslateOp().Set(vec(xyz))
            tint(obj,col)
            return obj
        self.body=G.Imageable(rig.prim)
        self.body.MakeInvisible()
        self.sheet=G.Mesh.Define(stage,root+'/Sheet')
        style(self.sheet,section(h[0],c),c)
        self.sheet_position=self.sheet.AddTranslateOp()
        # Mandrel and bearing marks. The mandrel is withdrawn axially only after
        # its radial release. Translations below are in the support datum frame.
        frame,self.withdraw=group('/Tools',(0.,0.,self.height))
        m='/Tools/Die'
        die,_=group(m)
        self.scale=die.AddScaleOp()
        self.radius=(c['R']-c['t']/2)*.001
        drum(m+'/Steel',(0,0,0),self.radius,.534,STEEL)
        drum(m+'/Shoulder',(0,-.2678,0),.0465,.002,NIGHT)
        drum(m+'/Plate',(0,-.2690,0),.043,.0012,INSET)
        drum(m+'/Hub',(0,-.2707,0),.028,.003,STEEL)
        drum(m+'/Socket',(0,-.2726,0),.018,.0018,NIGHT)
        drum(m+'/Pin',(0,-.2740,0),.011,.0018,BLUE)
        for i in range(8):
            angle=math.pi*i/4
            x,z=.036*math.sin(angle),.036*math.cos(angle)
            drum(m+'/Bolt%d'%i,(x,-.2703,z),.0026,.0023,EDGE)
            drum(m+'/Head%d'%i,(x,-.27155,z),.0014,.0005,INSET)
        drum('/Tools/Spindle',(0,.303,0),.023,.077,STEEL)
        drum('/Tools/SpindleBearing',(0,.329,0),.037,.02,GOLD)
        drum('/Tools/Drive',(0,.361,0),.111,.048,BLUE)
        drum('/Tools/DriveRing',(0,.336,0),.103,.003,STEEL)
        drum('/Tools/Body',(0,.333,0),.097,.004,NIGHT)
        self.work=[]
        for sign in (-1,1):
            p='/Tools/'+('Right' if sign>0 else 'Left')
            xf,tr=group(p)
            spin=xf.AddRotateYOp()
            r=(c['r']-c['t']/2)*.001
            drum(p+'/Barrel',(0.,0.,0.),r,.531,GOLD)
            for j in (-1,1):
                t=p+('/Near' if j<0 else '/Far')
                drum(t+'Journal',(0.,j*.269,0.),r,.008,STEEL)
                drum(t+'Cap',(0.,j*.274,0.),r*.92,.002,GOLD)
                drum(t+'Hub',(0.,j*.2758,0.),r*.56,.002,INSET)
                box(t+'Tick',(.002,j*.277,0.),(.005,.001,.0012),EDGE)
            drum(p+'/Axle',(0.,.303,0.),.0045,.062,STEEL)
            drum(p+'/Drive',(0.,.327,0.),r,.011,GOLD)
            self.work.append((sign,tr,spin))
        # Outboard supports clear the entire fork drive (half-width .1845 m).
        self.pads=[]
        for i,y in enumerate((-.225,.225)):
            p='/Lift'+str(i)
            head,tr=group(p)
            self.pads.append(tr)
            box(p+'/Jaw',(0,0,-.006),(.004,.058,.012),GOLD)
            # Keep the leading roller pair clear even during radial approach.
            box(p+'/Stem',(0,0,-.023),(.004,.046,.022),STEEL)
            box(p+'/Link',(.224,0,-.041),(.462,.042,.016),BLUE)
            box(p+'/Guide',(.449,0,-.043),(.033,.059,.057),INSET)
            box('/Upright'+str(i),(.46,y,.024),(.027,.036,.327),STEEL)
            box('/Stripe'+str(i),(.445,y,.024),(.005,.018,.323),BLUE)
            # The base of the fixed infeed table is 0.85 m below the arm datum.
            # Its top surface is 0.286 m above that floor. Keep both legs on
            # the outside of the sliding beam and clear the full drive stroke.
            bed_z = -.85 + .286 - self.base[2]
            box('/Foot'+str(i),(.494,y,-.136),(.10,.054,.073),NIGHT)
            box('/Column'+str(i),(.494,y,(-.1725+bed_z)*.5),(.070,.050,-.1725-bed_z),BLUE)
        box('/Beam',(.486,.542,.166),(.075,.995,.065),BLUE)
        box('/Gantry',(.505,.92,-.306),(.112,.14,1.045),STEEL)
        floor = -.85 - self.base[2]
        box('/Shoe',(.505,.92,(-.8285+floor)*.5),(.289,.28,-.8285-floor),BLUE)
        box('/Tools/Bridge',(.25,.373,0),(.478,.055,.037),STEEL)
        box('/Tools/Track',(.467,.373,0),(.115,.086,.096),NIGHT)
        box('/Tools/Lamp',(.467,.328,.017),(.079,.007,.009),MINT)
        box('/Tools/Rail',(.014,.37,0),(.144,.068,.144),BLUE)
        self.update(h[0])

    def update(self,r,out=0.,down=0.,clear=0.):
        offset=(1.-down)*self.height
        self.withdraw.Set(vec([0.,.605*out,self.height]))
        self.sheet_position.Set(vec([0.,0.,offset]))
        write_points(self.sheet,section(r,self.c))
        factor=(r['die_R']-self.c['t']/2)*.001/self.radius
        self.scale.Set(Gf.Vec3f(factor,1.,factor))
        for sign,tr,spin in self.work:
            x,z=r['roller']
            tr.Set(vec((sign*x*.001,0.,z*.001)))
            # Cosmetic index on a freely spinning tool. Frictionless normal
            # contact in the mechanics solve does not determine angular rate.
            spin.Set(-sign*(r['orbit_deg']-9.)*(self.c['R']+self.c['r'])/(self.c['r']-self.c['t']/2))
        for tr,y in zip(self.pads,(-.225,.225)):
            tr.Set(vec((0.,y,offset-self.radius-.003-.033*clear)))
    def reveal(self):
        p=np.array(self.sheet.GetPointsAttr().Get())
        b=np.array(UsdGeom.Mesh(self.rig.prim).GetPointsAttr().Get())
        if not np.array_equal(p,b) or digest(b)!=self.rig.fixture['profile_sha256']:
            raise ValueError('shape mismatch at handoff')
        self.sheet.MakeInvisible()
        self.body.MakeVisible()
        return dict(vertices=len(b),sha256=digest(p),max_point_discontinuity_m=0.,
            start_center_m=self.base.tolist(),released_profile=True)
