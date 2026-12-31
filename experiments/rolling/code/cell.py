"""USD drawing of solved shell coordinates and the measured fork / vehicle scene."""
from pathlib import Path
import csv,math,time,json
import numpy as np
from pxr import Gf,UsdGeom,UsdLux,UsdShade,Vt
import omni.timeline
from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
from fdw_sim.visualization.transfer_view import _finished_png
from fdw_sim.visualization.line_supply import camera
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
        for light in (p for p in stage.Traverse() if p.GetTypeName() in ('DistantLight','DomeLight')):
            light.GetAttribute('inputs:intensity').Set(1350. if light.GetTypeName()=='DistantLight' else 335.)
            if light.GetTypeName()=='DistantLight':
                G.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(24,-18,10))
                light.GetAttribute('inputs:angle').Set(12.)
        root='/World/RollFormer'
        G.Xform.Define(stage,root).AddTranslateOp().Set(vec(self.base))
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
        # Independent centre-line supports run between the fork saddles.
        self.pads=[]
        for i,y in enumerate((-.192,.192)):
            p='/Lift'+str(i)
            head,tr=group(p)
            self.pads.append(tr)
            box(p+'/Jaw',(0,0,-.006),(.004,.058,.012),GOLD)
            box(p+'/Stem',(0,0,-.023),(.012,.046,.022),STEEL)
            box(p+'/Link',(.224,0,-.041),(.462,.042,.016),BLUE)
            box(p+'/Guide',(.449,0,-.043),(.033,.059,.057),INSET)
            box('/Upright'+str(i),(.46,y,.024),(.027,.036,.327),STEEL)
            box('/Stripe'+str(i),(.445,y,.024),(.005,.018,.323),BLUE)
        box('/Stack',(.494,0,-.136),(.10,.53,.073),NIGHT)
        box('/Beam',(.486,.542,.166),(.075,.995,.065),BLUE)
        box('/Gantry',(.505,.92,-.306),(.112,.14,1.045),STEEL)
        box('/Shoe',(.505,.92,-.875),(.289,.28,.092),BLUE)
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
        for tr,y in zip(self.pads,(-.192,.192)):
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

class Recorder:
    def __init__(self,app,stage,rig,out,c,h):
        self.stage,self.out,self.app,self.h=stage,out,app,h
        self.cell=Station(stage,rig,c,h)
        self.frames=out/'frames'
        self.frames.mkdir()
        self.stream=(out/'frames.csv').open('x',newline='',buffering=1)
        self.table=csv.writer(self.stream,lineterminator='\n')
        self.table.writerow('index phase time_s view load_n gap_mm plastic_pct front_n rear_n fork_n amr_n origin'.split())
        self.count=0
        self.view=None
        self.cam=UsdGeom.Camera.Define(stage,'/World/Recorder')
        self.lens=self.cam.CreateFocalLengthAttr(28.)
        self.cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
        self.op=self.cam.AddTransformOp()
        self.vp=get_active_viewport()
        self.vp.camera_path=self.cam.GetPath()
        self.vp.resolution=(1280,720)
        self.first=0

    def snap(self,ph,seconds,view,eye,aim,measure,origin,lens=28.):
        path=self.frames/f'{self.count:05d}.png'
        self.lens.Set(lens)
        self.op.Set(Gf.Matrix4d().SetLookAt(vec(eye),vec(aim),Gf.Vec3d(0,0,1)).GetInverse())
        for _ in range(8 if view!=self.view else 3):self.app.update()
        self.view=view
        capture_viewport_to_file(self.vp,str(path))
        for _ in range(130):
            self.app.update()
            if _finished_png(path):break
            time.sleep(.005)
        if not _finished_png(path) or omni.timeline.get_timeline_interface().is_playing():
            raise RuntimeError('paused viewport capture failed '+str(path))
        self.table.writerow([self.count,ph,seconds,view,*measure,origin])
        if self.count%24==0:print('FRAME',self.count,ph,view,flush=True)
        self.count+=1

    def prelude(self):
        base=self.cell.base
        h=self.h
        center=base+[0.,0.,self.cell.height]
        steps=[i for i,r in enumerate(h) if r['phase']=='BEND']
        first,last=steps[0],steps[-1]
        for i,r in enumerate(h):
            if first<i<last and (i-first)%3:continue
            self.cell.update(r)
            ph=r['phase']
            a=(i-first)/(last-first)
            t=1.5*i/first if i<first else 1.5+16*a if i<=last else 17.5+3*(i-last)/(len(h)-1-last)
            if ph=='FLAT':
                u=smooth(i/first)
                eye=center+np.array([-.46,-.90,.37])*(1-u)+np.array([-.15,-.91,.155])*u
                aim=center+[0.,-.096,-.026]
                view='blank'
            elif ph=='BEND':
                side=smooth((a-.10)/.48)
                zoom=smooth((a-.34)/.58)
                angle=smooth((a-.68)/.32)
                eye=center+[-.15+.15*side-.235*angle,-.91+.295*zoom,.155-.147*side+.182*angle]
                aim=center+[0.,-.096-.092*zoom,-.026+.046*side-.012*zoom]
                view='forming'
            else:
                u=smooth((i-last)/(len(h)-1-last))
                aim=center+[0.,-.188,.008+.025*u]
                eye=center+[-.235+.12*u,-.615+.095*u,.19+.055*u]
                view='release'
            self.snap(ph,t,view,eye,aim,[r['load_n'],r['gap_mm'],r['plastic_pct'],'','','',''],i)
        last=h[-1]
        f=[0.,last['gap_mm'],last['plastic_pct'],'','','','']
        for j in range(1,37):
            u=smooth(j/36)
            self.cell.update(last,out=u)
            eye=center+[-.72-.16*u,-.75+.45*u,.43]
            aim=center+[0.,.23*u,.012]
            self.snap('EXTRACT',20.5+3*j/36,'extract',eye,aim,f,len(h)-1)
        for j in range(1,34):
            u=smooth(j/33)
            self.cell.update(last,out=1.,down=u)
            p=center-[0.,0.,self.cell.height*u]
            self.snap('LOWER',23.5+3*j/33,'lift',p+[-.80,-.60,.30],p+[0.,0.,-.06],f,len(h)-1)
        for j in range(1,12):
            self.cell.update(last,out=1.,down=1.,clear=smooth(j/11))
            self.snap('HANDOFF',26.5+j/11,'lift',base+[-.8,-.6,.30],base+[0.,0.,-.06],f,len(h)-1)
        info=self.cell.reveal()
        self.snap('HANDOFF',27.6,'lift',base+[-.8,-.6,.30],base+[0.,0.,-.06],f,len(h)-1)
        (self.out/'continuity.json').write_text(json.dumps(info,indent=2))
        print('SHARED PROFILE',info,flush=True)

    def transfer(self,row):
        k=row['step']
        ph=row['phase']
        u=row['u']
        gap=dict(INFEED_SETTLE=12,INFEED_EXTEND=10,INFEED_LOWER=8,INFEED_RETRACT=10,
                 SUPPLY_TRANSPORT=42,SUPPLY_DOCK=12)[ph]
        if k%gap and u!=1. and k!=1:return
        center,v,f=[np.asarray(row[key]) for key in ('center_m','cradle_m','infeed_m')]
        if ph=='INFEED_SETTLE':
            eye=center+[-.8,-.6,.30]
            aim=center+[0.,0.,-.06]
        elif ph=='INFEED_EXTEND':
            aim=(center+v)*.5+[0.,0.,-.09]
            eye=aim+[-1.15,-1.9,1.15]
        elif ph=='INFEED_LOWER':
            aim=v+[0.,0.,.012]
            eye=aim+[-1.03,-.53,.34]
        elif ph=='INFEED_RETRACT':
            aim=center+[.22,0.,-.13]
            eye=aim+[-1.33,-1.33,.87]
        else:
            eye,aim=camera(ph,u,center,v)
        loads=row['cradle_n']
        self.snap(ph,27.6+row['time_s'],ph,eye,aim,
            ['','','',sum(loads[:2]),sum(loads[2:]),sum(row['infeed_n']),sum(loads)],k,24.)
    def finish(self):
        self.stream.close()
        if self.count!=len(list(self.frames.glob('*.png'))):raise ValueError('incomplete film')
        print('RENDERED',self.count,flush=True)
