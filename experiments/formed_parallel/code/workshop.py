"""Noncolliding floor graphics and backdrop, in the weld robot's reference frame."""
from fdw_sim.visualization.line_supply import _box

def context(stage,scene):
    from pxr import UsdGeom,Gf
    def bar(key,x,y,z,w,d,h,color):
        _box(stage,'/World/PlantBackdrop/'+key,(x,y,z),(w,d,h),color,1.)
    sea=(.012,.138,.143)
    blue=(.025,.069,.117)
    navy=(.012,.033,.052)
    wall=(.115,.164,.20)
    ice=(.33,.59,.62)
    # Partial back wall, service bays and floor lines outside the carrier sweep.
    bar('Rear',-.55,3.36,.56,28.6,.16,2.82,wall)
    for j,x in enumerate(range(-14,15,3)):
        bar('I'+str(j),x,3.21,.62,.135,.18,2.94,navy)
        bar('B'+str(j),x,3.08,-.48,.18,.1,.72,(.8,.36,.021))
        if x<13:
            for i in range(3):
                bar(f'Glass{j}_{i}',x+.57+.932*i,3.25,1.11,.894,.06,1.,(.115,.275,.329))
    bar('Beam',-.55,3.10,2.,28.6,.21,.15,navy)
    bar('Trim',-.55,3.05,.51,28.6,.03,.04,ice)
    for i,(x,y,w,d,color) in enumerate([(-9.18,-5.07,2.75,2.67,sea),(.94,.64,2.57,2.65,blue),
                                        (10.26,-3.61,2.66,2.30,sea),(-7.81,-2.,1.9,1.58,blue)]):
        bar('Zone%d'%i,x,y,-.848,w,d,.002,color)
        for dx in (-1,1):
            for dy in (-1,1):
                pre=f'Corner{i}_{int(dx+1)}{int(dy+1)}'
                bar(pre+'X',x+dx*(w/2-.23),y+dy*(d/2-.038),-.846,.46,.065,.001,ice)
                bar(pre+'Y',x+dx*(w/2-.038),y+dy*(d/2-.23),-.846,.065,.46,.001,ice)
    # Storage fixtures are outside the transport lanes and outside both work envelopes.
    for j,x in enumerate([-10.,-6.,3.2,7.2]):
        scene.add_steel_shelving(position=(x,2.45,-.85),num_bays=3,num_levels=4,
                                 total_height=1.60,name=f'Stock{j}')
        for i in range(3):
            for k in range(3):
                for q in range(2):
                    if (i+q+k+j)%5==1:continue
                    cx=x+i*1.2+.31+q*.56
                    z=-.85+.15+1.4*k/3+.142
                    name=f'Tote{j}_{i}{k}{q}'
                    bar(name,cx,2.44,z,.495,.419,.25,[blue,sea,navy][(j+i+q)%3])
                    bar(name+'Label',cx,2.226,z,.237,.01,.074,ice)
    for j in range(20):
        bar('Walk%d'%j,-12.+j*1.25,-7.22,-.847,.95,.045,.002,(.66,.41,.04))
    # All three asset builders add lights. Use a single key and distributed ambient lighting.
    for p in stage.Traverse():
        if p.GetTypeName()=='DistantLight':
            p.GetAttribute('inputs:intensity').Set(1050. if str(p.GetPath()).startswith('/World/Station/') else 0.)
            if str(p.GetPath()).startswith('/World/Station/'):
                UsdGeom.Xformable(p).AddRotateXYZOp().Set(Gf.Vec3d(23.,-19.,8.))
                p.GetAttribute("inputs:angle").Set(10.)
