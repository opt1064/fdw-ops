"""Rolling cell. Run with the Isaac Sim Python via run.sh."""
import argparse,csv,json,sys,time,os,traceback
from pathlib import Path
import numpy as np
import math
from roll import metrics,gate
sys.path.insert(0,str(Path.cwd()))

def run(app,out,record):
    import omni.usd,omni.timeline
    from pxr import UsdGeom,UsdPhysics,UsdLux,Gf
    from fdw_sim.visualization.scene_builder import SceneBuilder,SceneConfig
    from transfer import TransferRig
    import shell
    data=json.loads((out/'bend.json').read_bytes())
    c,h,s=[data[k]for k in ('config','steps','summary')]
    result=metrics(c,h)
    for k,v in result.items():
        if abs(v-s[k])>1.e-6:raise ValueError('mismatched solution')
    gate(result)
    ctx=omni.usd.get_context()
    if not ctx.new_stage():raise RuntimeError('new stage failed')
    stage=ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdPhysics.SetStageKilogramsPerUnit(stage,1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim())
    scene=SceneBuilder(SceneConfig(root_prim_path="/World/Station",add_default_lighting=False))
    scene.add_ground_plane(size=38.,center=(0.,-2.,-.85))
    scene.add_cell_workbench("Weld",position=(.79,.65,-.85),size=(1.8,1.8,.8),color=(.047,.063,.08))
    def configure(stage,f):return shell.handoff(stage,f,c,h[-1])
    rig=TransferRig(stage,out,s['mass_kg'],configure)
    print('AUTHOR',rig.fixture,flush=True)
    def cb(row):pass
    if record:
        from cell import Recorder
        rec=Recorder(app,stage,rig,out,c,h)
        rec.prelude()
        cb=rec.transfer
    r=rig.run(cb)
    if record:rec.finish()
    print('SUPPLY',r['status'],r['final_position_error_m'],r['final_roll_deg'],flush=True)
    print('[ROLL] PASSED',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,renderer='PathTracing',anti_aliasing=0,
        samples_per_pixel_per_frame=1,max_bounces=3,denoiser=True,width=1280,height=720,
        disable_viewport_updates=not args.record,extra_args=['--/app/useFabricSceneDelegate=false']))
    code=2
    try:
        run(app,args.out,args.record)
        code=0
    except BaseException:
        traceback.print_exc()
    finally:app.close(exit_code=code)
    return code

if __name__=='__main__':sys.exit(main())
