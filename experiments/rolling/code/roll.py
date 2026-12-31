"""Symmetric, quasi-static wrapping of an initially flat sheet. Distances mm, loads N.
Hinges integrate an elastoplastic bending law with linear isotropic hardening.
Angles are unknowns, not targets. The two normal contact fields transmit all
loads from the tools. The centre line is held by a symmetric feed clamp.
"""
import numpy as np
import math, json, argparse, sys
from pathlib import Path

def config(n=120,R=50.95,r=8.,K=500000.,sigma=215.,h=.003):
    return dict(n=n,R=R,r=r,K=K,sigma=sigma,E=210000.,h=h,t=3.,width=525.,
                length=318.49947602220345,density=7850.)

def suffix(v,axis=0):
    return np.flip(np.cumsum(np.flip(v,axis=axis),axis=axis),axis=axis)

class Section:
    def __init__(self,c):
        self.c=c
        n=self.n=c['n']
        self.dl=c['length']/(2*n)
        self.ds=np.full(n,self.dl)
        self.ds[0]*=.5
        self.EI=c['E']*c['width']*c['t']**3/12
        self.My=c['sigma']*c['width']*c['t']**2/4
        self.H=c['h']*self.EI
        self.theta=np.zeros(n)
        self.p=self.theta.copy()
        self.a=self.theta.copy()
        self.j=np.arange(n)
        self.ij=np.maximum.outer(self.j,self.j)
        self.xy0=np.array([0.,-c['R']])
        self.prev=0.
        self.hist=[]

    def calc(self,q,full=True):
        n,c=self.n,self.c
        a=np.column_stack((np.cos(q),np.sin(q)))*self.dl
        xy=np.cumsum(a,axis=0)+self.xy0
        cur=np.diff(q,prepend=0.)/self.ds
        kt=self.EI*(cur-self.p)
        f=np.abs(kt)-self.My-self.H*self.a
        dp=np.maximum(f,0.)/(self.EI+self.H)
        p=self.p+np.sign(kt)*dp
        M=self.EI*(cur-p)
        E=np.dot(self.ds,.5*M*M/self.EI+dp*(self.My+self.H*(self.a+.5*dp)))
        F=np.zeros_like(a)
        hxx=np.zeros(n)
        hzz=np.zeros(n)
        hxz=np.zeros(n)
        forces=[]
        for ctr,r in ((self.roller,c['r']), (np.zeros(2),self.die_R)):
            v=xy-ctr
            dist=np.maximum(np.sqrt((v*v).sum(1)),1.e-10)
            hit=(dist<r) & self.tool
            push=c['K']*np.where(hit,r-dist,0.)
            forces.append(push)
            E+=.5*np.dot(push,push)/c['K']
            if full:
                u=v/dist[:,None]
                F+=push[:,None]*u
                g=-push/dist
                k=c['K']*hit-g
                hxx+=k*u[:,0]**2+g
                hzz+=k*u[:,1]**2+g
                hxz+=k*u[:,0]*u[:,1]
        if not full:return E
        S=suffix(F)
        ux,uz=-a[:,1],a[:,0]
        grad=M.copy()
        grad[:-1]-=M[1:]
        grad-=ux*S[:,0]+uz*S[:,1]
        A=(np.outer(ux,ux)*suffix(hxx)[self.ij]+np.outer(uz,uz)*suffix(hzz)[self.ij]+
            (np.outer(ux,uz)+np.outer(uz,ux))*suffix(hxz)[self.ij])
        tangent=np.where(f>0,self.EI*self.H/(self.EI+self.H),self.EI)/self.ds
        A[self.j,self.j]+=tangent+(a*S).sum(1)
        i=self.j[:-1]
        A[i,i]+=tangent[1:]
        A[i,i+1]-=tangent[1:]
        A[i+1,i]-=tangent[1:]
        return E,grad,A,xy,p,self.a+dp,M,forces

    def step(self,roller,phase,tool=True,collapse=0.):
        self.die_R=self.c['R']-collapse
        self.tool,self.roller=tool,np.asarray(roller)
        q=self.theta.copy() if tool else np.cumsum(self.p*self.ds)
        for it in range(160):
            E,g,A,xy,p,b,M,forces=self.calc(q)
            res=float(np.max(abs(g)))
            if res<.01:break
            delta=np.linalg.solve(A,-g)
            if np.dot(g,delta)>=0:
                eps=max(-np.linalg.eigvalsh(A)[0]+1000.,1000.)
                delta=np.linalg.solve(A+eps*np.eye(self.n),-g)
            rate=min(1.,.11/max(np.max(abs(delta)),1.e-10))
            for _ in range(30):
                if self.calc(q+rate*delta,False)<=E+1.e-4*rate*(g@delta)+1.e-7:break
                rate*=.5
            q+=rate*delta
        else:
            raise RuntimeError(f"failed step {len(self.hist)} {roller} {res} {E}")
        self.theta,self.p,self.a=q,p,b
        row=dict(die_R=self.die_R,phase=phase,tool=tool,roller=self.roller.tolist(),theta=q.tolist(),
            xy=np.vstack((self.xy0,xy)).tolist(),moment=M.tolist(),plastic=p.tolist(),
            accumulated=b.tolist(),roll_n=[0.,*forces[0].tolist()],mandrel_n=[0.,*forces[1].tolist()],
            torque_residual=res,iterations=it,plastic_pct=100*float(np.mean(b>1.e-10)),
            gap_mm=float(2*xy[-1,0]),load_n=float(forces[0].sum()),turn_deg=math.degrees(q[-1]))
        self.hist.append(row)
        return row

def solve(c,steps=480,end=172.,press=-.075,verbose=False,disabled=False):
    model=Section(c)
    R,r=c['R'],c['r']
    def move(angle,relief,phase,on=True,collapse=0.):
        a=math.radians(angle)
        xy=(R+r+relief)*np.array([math.sin(a),-math.cos(a)])
        row=model.step(xy,phase,on and not disabled,collapse)
        row.update(orbit_deg=angle,relief_mm=relief)
        if verbose and (len(model.hist)%25==0 or phase=='UNLOAD'):
            print(len(model.hist),phase,"%.2f deg, gap %.3f, load %.2f, %d iters, %.2f%% yield"%
                  (angle,row['gap_mm'],row['load_n'],row['iterations'],row['plastic_pct']),flush=True)
    start=math.degrees(math.asin((r+1.)/(R+r-press)))
    for off in np.linspace(10.,-press,13):move(start,float(off),"FLAT" if off>-press else "BEND")
    for a in np.linspace(start,end,steps+1)[1:]:
        move(float(a),-press,"BEND")
    for off in (.0,.03,.08,.2,.5,1.,2.,4.,6.,9.,12.,16.,22.,30.):move(end,off-press,"UNLOAD")
    for relief in (.015,.04,.08,.12,.18,.25,.32,.43,.6,.8,1.,1.25,1.5):move(end,31.,"UNLOAD",True,relief)
    move(end,34.,"UNLOAD",False,1.5)
    return model.hist


def metrics(c,h):
    last=h[-1]
    b=[e for e in h if e['phase']=='BEND']
    end=b[-1]
    released=next(e for e in h if e['phase']=='UNLOAD' and e['load_n']==0)
    p=np.array(last['xy'])
    t=c['t']
    x,z=p.T
    # Least-squares circle, free centre on the symmetry line. No shape correction.
    zc,intercept=np.linalg.lstsq(np.column_stack((2*z,np.ones_like(z))),x*x+z*z,rcond=None)[0]
    r=math.sqrt(intercept+zc*zc)
    ds=np.full(c['n'],c['length']/(2*c['n']));ds[0]*=.5
    EI=c['E']*c['width']*c['t']**3/12
    My=c['sigma']*c['width']*c['t']**2/4
    return dict(mass_kg=c['density']*c['length']*t*c['width']*1e-9,
        half_nodes=c['n']+1,steps=len(h),loaded_gap_mm=end['gap_mm'],
        rollers_clear_gap_mm=released['gap_mm'],residual_gap_mm=last['gap_mm'],
        residual_inner_gap_mm=last['gap_mm']-t*math.sin(last['theta'][-1]),
        residual_outer_gap_mm=last['gap_mm']+t*math.sin(last['theta'][-1]),
        rms_midline_fit_mm=float(np.sqrt(np.mean((np.hypot(x,z-zc)-r)**2))),
        geometric_center_z_mm=float(zc),fitted_od_mm=float(2*r+t),
        yielded_pct=last['plastic_pct'],peak_per_roller_N=max(s['load_n'] for s in h),
        loaded_turn_deg=2*end['turn_deg'],free_turn_deg=2*last['turn_deg'],
        effective_straight_tail_each_mm=float(ds[np.array(last['accumulated'])==0.].sum()),
        max_free_moment_Nmm=max(map(abs,last['moment'])),
        max_torque_residual_Nmm=max(e['torque_residual']for e in h),
        max_penetration_mm=max(max(max(e['roll_n']),max(e['mandrel_n']))for e in h)/c['K'],
        plastic_dissipation_J=2.*My*float(ds@last['accumulated'])/1000,
        stored_hardening_J=c['h']*EI*float(ds@np.square(last['accumulated']))/1000,
        min_signed_corner_gap_mm=min(e['gap_mm']-t*abs(math.sin(e['theta'][-1]))for e in h),
        min_roller_clearance_mm=min(2.*(e['roller'][0]-c['r'])+t for e in h))

def gate(s):
    if (not all(math.isfinite(v) for v in s.values()) or
       s['min_signed_corner_gap_mm']<=0 or s['min_roller_clearance_mm']<=0 or
       s['max_penetration_mm']>.2 or s['max_torque_residual_Nmm']>.1 or
       s['max_free_moment_Nmm']>.1 or s['yielded_pct']<85 or
       not 0.<s['residual_gap_mm']<5. or not 103.<s['fitted_od_mm']<107. or
       s['peak_per_roller_N']<=0):
        raise ValueError("not eligible for rigid handoff")

def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--controls',action='store_true')
    args=p.parse_args()
    base=args.output
    base.mkdir(exist_ok=True,parents=True)
    c=config()
    h=solve(c)
    s=metrics(c,h)
    print('ROLL',s,flush=True)
    with (base/'bend.json').open('x') as out:json.dump(dict(config=c,steps=h,summary=s),out,allow_nan=False)
    gate(s)
    if args.controls:
        rows=[dict(name='nominal',config=c,summary=s,accepted=True)]
        trials=[('no_roller',c,dict(disabled=True)),
                ('elastic',config(sigma=1.e8),{}),
                ('incomplete_travel',c,dict(end=125.)),
                ('overclosed',config(n=100,R=51.,r=12.,K=3.e5),dict(steps=380,end=167.,press=.008)),
                ('coarse',config(n=80,K=750000.),dict(steps=320)),
                ('fine',config(n=160,K=375000.),dict(steps=640)),
                ('finer',config(n=200,K=300000.),dict(steps=800)),
                ('more_increments',c,dict(steps=960)),('higher_yield',config(sigma=290.),{})]
        for key,a,kwargs in trials:
            try:
                trace=solve(a,**kwargs)
                ss=metrics(a,trace)
                try:gate(ss);ok=True
                except ValueError:ok=False
                row=dict(name=key,config=a,options=kwargs,summary=ss,accepted=ok)
                print(key,ss['residual_gap_mm'],ok,flush=True)
            except (RuntimeError,ValueError) as exc:
                row=dict(name=key,config=a,options=kwargs,error=str(exc),accepted=False)
                print(key,'solver failed',exc,flush=True)
            rows.append(row)
        with (base/'controls.json').open('x')as out:json.dump(rows,out,allow_nan=False,indent=2)
        assert rows[1]['summary']['peak_per_roller_N']==0 and not any(x['accepted'] for x in rows[1:5])

if __name__=='__main__':main()
