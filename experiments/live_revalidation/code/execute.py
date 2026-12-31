"""Closed-loop verification of the FDW FANUC torch approach. Simulation only."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import os,csv,traceback,hashlib
from gate import LiveGuard,measurement,message,immediate
from collections import deque
ROOT = Path.cwd()
HERE=Path(__file__).resolve().parent
CASES=HERE.parent/'inputs/cases.json'
sys.path.insert(0, str(ROOT))


def run(app, args, log, report):
    import numpy as np
    from pxr import Gf, PhysicsSchemaTools, UsdGeom, UsdPhysics
    import omni.usd
    import omni.physics.tensors
    import omni.physx
    import omni.timeline
    from isaacsim.core.api import World
    from omni.physx.bindings._physx import ContactEventType
    from fdw_sim.visualization.robot_loader import get_isaac_assets_root, resolve_robot_usd_path, ROBOT_CATALOG
    from fdw_sim.visualization.gripper_mount_test import mount_fanuc_gripper
    from fdw_sim.visualization.mounted_arm_motion_test import UsdMountedArmModel
    from fdw_sim.visualization.tool_diagnostics import load_tool_configuration
    from fdw_sim.visualization.gripper_motion_test import (
        inspect_motion_prerequisites, bind_live_gripper, compose_gripper_experiment,
        ensure_physx_attachment, NativeGripperArticulation, ManualPhysxStepper, PrimaryPositionServo)
    from fdw_sim.visualization.physical_grasp_test import ContactEvidence
    from fdw_sim.visualization.pipe_lift import initialize_arm, build_experiment
    from fdw_sim.visualization.scene_builder import SceneBuilder, SceneConfig
    from fdw_sim.visualization.pipe_transfer import monitor_environment
    from fdw_sim.visualization import tool_change as change, weld_trace as trace
    from fdw_sim.visualization.tool_rack import build_rack
    from fdw_sim.visualization.pipe_fixture import build_weld_jig
    from fdw_sim.visualization.weld_clamps import build_clamps
    from pxr import Sdf, UsdShade

    dt = 1/120
    tools = load_tool_configuration(ROOT / "fdw_sim/config/fanuc_tooling.yaml")
    source = get_isaac_assets_root().rstrip("/") + "/" + tools["tools"]["gripper"]["candidate_usd_subpath"]
    context = omni.usd.get_context()
    if not context.open_stage(source):
        raise RuntimeError("failed to open Robotiq asset")
    for _ in range(3):
        app.update()
    original = context.get_stage()
    setup = inspect_motion_prerequisites(original)
    meters = UsdGeom.GetStageMetersPerUnit(original)
    identifier = original.GetRootLayer().identifier
    up = str(UsdGeom.GetStageUpAxis(original))
    default = original.GetDefaultPrim().GetPath()
    if not context.new_stage():
        raise RuntimeError("could not create isolated stage")
    stage = context.get_stage()
    compose_gripper_experiment(stage, identifier, meters=meters, up_axis=up, default_prim_path=default)
    mount = mount_fanuc_gripper(stage, resolve_robot_usd_path(ROBOT_CATALOG["fanuc_crx10ia"]), setup)
    model = UsdMountedArmModel(stage, mount)
    scene = SceneBuilder(SceneConfig(root_prim_path="/World/Station"))
    paths = trace.plan(model)
    initial = paths["CLEAR_RACK" if args.mode=="seam" else "APPROACH"][0]
    scene._add_default_lighting()
    scene.add_ground_plane(size=12., center=(0., 0., -.85))
    bench = scene.add_cell_workbench("Weld", position=(.79, .65, -.85), size=(1.8, 1.8, .8),
                                     color=(.047, .063, .080))
    scene.add_pipe_base_plate("Weld", (-.79, -.65, .85))
    stage.RemovePrim(bench+"/InputBuffer")
    for name in ("Workbench", "OutputBuffer", "FanucBasePlate"):
        UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(bench+"/"+name))
    fixture = build_experiment(stage, trace.TARGET, .25, with_cradle=False)
    UsdGeom.Mesh.Get(stage, fixture["block_path"]).GetDisplayColorAttr().Set([Gf.Vec3f(.058, .24, .30)])
    mat=UsdShade.Material.Get(stage,"/World/TestMaterial")
    jig=build_weld_jig(stage,"/World/WeldJig",trace.TARGET,physical=True,material=mat)
    # The V faces keep their original material/contact settings. Rear slide has a
    # shortened post to allow 14mm travel above the base, no change to pipe geometry.
    slidepath="/World/RearSlide"
    slide=UsdGeom.Xform.Define(stage,slidepath)
    slide.AddTranslateOp().Set(Gf.Vec3d(*trace.TARGET))
    slide.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.))
    UsdPhysics.RigidBodyAPI.Apply(slide.GetPrim()).CreateKinematicEnabledAttr(True)
    layer=stage.GetRootLayer()
    for shape in ('RearLeft','RearRight','RearLeftCheek','RearRightCheek','RearPost'):
        old=jig['root_path']+'/'+shape
        new=slidepath+'/'+shape
        if not Sdf.CopySpec(layer,Sdf.Path(old),layer,Sdf.Path(new)) or not stage.RemovePrim(old):
            raise RuntimeError("slide construction failed")
        if shape=='RearPost':
            post=stage.GetPrimAtPath(new)
            pos=post.GetAttribute('xformOp:translate')
            scale=post.GetAttribute('xformOp:scale')
            pos.Set(pos.Get()+Gf.Vec3d(0.,0.,.008))
            scale.Set(scale.Get()-Gf.Vec3f(0.,0.,.016))
    rails=[p.replace('/World/WeldJig/Rear','/World/RearSlide/Rear') for p in jig["support_paths"]]
    clamps=build_clamps(stage,trace.TARGET,mat)
    drives=[UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(p),"linear").GetTargetPositionAttr()
              for p in clamps["joint_paths"]]
    fixture.update(support_path=jig["root_path"],support_paths=rails,
                   target_support_path=clamps["root_path"],target_support_paths=clamps["pad_paths"])
    monitor_environment(stage, mount, fixture)
    rack = build_rack(stage, change.GRIPPER, change.TORCH, mount["gripper_base_path"])
    locks = change.ToolLocks(stage, mount, model, rack)
    initialize_arm(stage, mount, model, initial, parked_gripper=locks.gripper_home)
    trace.start_mounted(stage,model,locks,initial,expected_flange=model.predict(initial)[0][:3,3])
    report.update(fixture=fixture,dt_sec=dt,rack=rack,clamps=clamps,target_m=trace.TARGET.tolist(),
                  initial_rad=initial.tolist(),scope="FANUC torch dry approach with an actuated rear V saddle, no arc",
                  Python=sys.version,numpy=np.__version__)
    if args.mode=='seam':
        from fdw_sim.visualization.line_welding import LineWeld
        weld=LineWeld(stage,fixture,dt)
    capture=None
    if args.capture:
        from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
        from fdw_sim.visualization.transfer_view import _finished_png
        camera=UsdGeom.Camera.Define(stage,"/World/LiveCamera")
        camera.CreateFocalLengthAttr(27.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.005,100.))
        cam_op=camera.AddTransformOp()
        viewport=get_active_viewport()
        viewport.camera_path=camera.GetPath()
        viewport.resolution=(1280,720)
        def camera_at(t):
            aim=trace.TARGET+np.array([-.025,.035,.085])
            eye=aim+np.array([-.35,.74,.20])
            cam_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*aim),Gf.Vec3d(0,0,1)).GetInverse())
        camera_at(0)
        capture=capture_viewport_to_file
        (args.out/'frames').mkdir()
    scene_path = "/World/GripperPhysicsScene"
    world = World(stage_units_in_meters=meters, physics_dt=dt, rendering_dt=dt, physics_prim_path=scene_path)
    world.get_physics_context().set_gravity(-9.81)
    world.reset()
    world.pause()
    interface = omni.physx.get_physx_simulation_interface()

    def attach():
        world.pause()
        app.update()
        attachment = ensure_physx_attachment(interface, context.get_stage_id())
        omni.physx.get_physx_interface().set_simulation_layer(stage.GetRootLayer().identifier)
        return attachment

    art, names, binding = bind_live_gripper(context.get_stage, world, NativeGripperArticulation,
        omni.physics.tensors.create_simulation_view, physics_scene_path=scene_path,
        prepare_attachment=attach, articulation_path=mount["gripper_root_path"])
    stage.SetEditTarget(stage.GetRootLayer())
    report["binding"] = binding
    index = binding["commanded_joint_index"]
    arm = art._simulation_view.create_articulation_view(mount["arm_articulation_path"])
    if arm.count != 1 or list(arm.shared_metatype.dof_names) != list(model.names):
        raise RuntimeError("expected a separate six-axis FANUC articulation")
    if not np.max(np.abs(arm.get_dof_positions()[0]-initial)) < .01:
        raise RuntimeError("initial arm pose mismatch")
    report["drives"] = art.configure_primary_damping(index, 10.)
    servo = PrimaryPositionServo(lambda: art.get_joint_positions()[index],
                                 lambda q: art.set_primary_target(q, index), setup["limit_rad"], dt)
    pipe = art._simulation_view.create_rigid_body_view(fixture["block_path"])
    if pipe.count != 1 or not math.isclose(float(pipe.get_masses().flat[0])*fixture["kilograms_per_unit"],
                                             .25, rel_tol=1e-4):
        raise ValueError("live pipe mass or body count mismatch")
    torch = art._simulation_view.create_rigid_body_view(rack["torch_path"])
    if torch.count != 1 or not math.isclose(float(torch.get_masses().flat[0])*fixture["kilograms_per_unit"],
                                            rack["torch_mass_kg"], rel_tol=1e-4):
        raise ValueError("live torch mass or body count mismatch")
    gravity = UsdPhysics.Scene.Get(stage, scene_path).GetGravityMagnitudeAttr().Get()
    if not math.isclose(gravity*meters, 9.81, abs_tol=.001):
        raise RuntimeError("unexpected gravity")
    contact = ContactEvidence(fixture, setup["pad_paths"], context.get_stage_id(), dt,
                              PhysicsSchemaTools.intToSdfPath, ContactEventType.CONTACT_LOST)
    dock = change.RackContacts(rack, contact)
    subscription = interface.subscribe_contact_report_events(dock.callback)
    if subscription is None:
        raise RuntimeError("contact subscription unavailable")
    stepper = ManualPhysxStepper(interface,
        lambda: omni.physx.get_physx_interface().update_transformations(False, True),
        lambda: None,
        omni.timeline.get_timeline_interface().is_playing, stage_id=context.get_stage_id(), dt=dt)
    rear=art._simulation_view.create_rigid_body_view(slidepath)
    if rear.count!=1:raise RuntimeError('missing rear slide')
    ids=np.array([0],np.int32)
    def tick(qcmd,shift,fraction):
        rear.set_kinematic_targets(np.array([[*(trace.TARGET-[0,0,shift/1000]),0,0,0,1]],np.float32),ids)
        for drive in drives:
            if not drive.Set(fraction*clamps['nominal_command_m']):raise RuntimeError('clamp drive')
        arm.set_dof_position_targets(np.array([qcmd],np.float32),ids)
        servo.command(math.radians(4.))
        dock.begin_step()
        stepper.step()
        q=np.array(arm.get_dof_positions()[0],float)
        if not np.isfinite(q).all() or np.any(q<model.limits[:,0]-.001) or np.any(q>model.limits[:,1]+.001) or np.max(abs(q-qcmd))>.03:
            raise RuntimeError("joint limit or excessive tracking error")
        force=contact.read()
        pm=trace.body_pose(pipe.get_transforms()[0],meters)
        torch_m=trace.body_pose(torch.get_transforms()[0],meters)
        obs=locks.observe(model,q)
        tip=trace.observe_tip(model,q,obs,torch_m)
        sf=contact.support_forces
        sample=dict(xyz=((pm[:3,3]-trace.TARGET)*1000).tolist(),axis=pm[:3,1].tolist(),
             rails=[sf[p] for p in rails],clamps=[sf[p] for p in clamps["pad_paths"]],
             pad=max(force['left'],force['right']),locks=obs['locks'],
             clear=1000*math.dist(obs['gripper_xyz_m'],pm[:3,3]))
        actual=(trace.TARGET[2]-rear.get_transforms()[0][2])*1000
        if abs(shift-actual)>.1:raise RuntimeError(f"rear tracking {actual} vs {shift}")
        return sample,tip['tcp_m'],q.tolist(),float(actual),float(tip["fk_tcp_error_m"])*1000

    for h in range(260):
        s,tcp,q,_,_=tick(initial,0.,trace.smooth((h-35)/145.))
        if h%40==19:print('settle',h,immediate(s),s['xyz'],s['rails'],s['clamps'],flush=True)
    if capture:
        for i in range(24):app.update()
    if args.mode=='seam':
        from seam import guarded_seam
        def snap(t):
            if not capture:return
            camera_at(t)
            for _ in range(5):app.update()
            path=args.out/'frames'/f'{t:05d}.png'
            capture(viewport,str(path))
            for _ in range(90):
                app.update()
                if _finished_png(path):return
                time.sleep(.004)
            raise RuntimeError('missing frame '+str(t))
        guarded_seam(args,plan(args)[0][0],stimulus,tick,paths,trace,torch,pipe,model,locks,weld,report,snap)
        report.update(physics=stepper.diagnostics(),cases_sha256=hashlib.sha256(CASES.read_bytes()).hexdigest())
        world.pause()
        return
    fc=0
    report['trials']=[]
    with (args.out/'ticks.csv').open('x',newline='') as stream,(args.out/'frames.csv').open('x',newline='') as output:
        csvlog=csv.writer(stream,lineterminator='\n')
        framelog=csv.writer(output,lineterminator='\n')
        framelog.writerow('index trace policy t'.split())
        csvlog.writerow(('trace variant policy t stage reason stable rev dispatch progress shift_mm x_mm y_mm z_mm ax ay az fl_n fr_n rl_n rr_n c0 c1 c2 c3 pad_n locks_ok clear_mm tcp_x tcp_y tcp_z q0 q1 q2 q3 q4 q5 actual_shift_mm fk_mm local_rx elapsed_us '+ ' '.join('cmd'+str(i) for i in range(6))).split())
        prior_shift=0.
        for case,policy in plan(args):
            key=dict(order="JOB_"+case['trace'],part="TUBE_"+case['trace'],op='WELD',attempt=2)
            ctl=LiveGuard(key,policy)
            history=deque(maxlen=12)
            messages=[]
            progress=0
            qcmd=initial.copy()
            hold_q=None
            catchup=0
            target_before_hold=None
            prev=''
            name=case['trace']
            print('BEGIN',name,policy,flush=True)
            # Continuous fixture state, no pipe position writes between trials.
            # STUCK is followed by a separate mechanical restoration interval.
            for h in range(150):
                tick(initial,prior_shift*(1.-trace.smooth((h+1)/100.)),1.)
            for t in range(-120,961):
                if not app.is_running():raise RuntimeError("application stopped")
                shift=stimulus(case,t)
                sample,tcp,q,actual,fk=tick(qcmd,shift,1.)
                now=time.perf_counter_ns()
                history.append(sample)
                # Simulated network relay. Preserve origin timestamp even for delayed delivery.
                if t==case['state_acq']:
                    messages.append(message(key,t,'state',value=measurement(history),rev=1,rx=case['state_rx']))
                if t==0:
                    messages.append(message(key,t,'done',value='DONE',result=ctl.rid,rx=case['due']))
                if t==case['change'] and case['negative_rx'] is not None:
                    messages.append(message(key,t,'state',value=dict(measurement(history),valid=not bool(immediate(sample))),rev=2,rx=case['negative_rx']))
                packet=dict(id=key,source='fixture',acq=t,rx=t,valid=True,sample=sample)
                if (name=='LOST' and t>=3) or (name=='MIDLOST' and t>=95):packet=None
                stage_name,reason,dispatch=ctl.update(t,packet,[e for e in messages if e['rx']==t])
                # Re-anchor once at the last measured pose. Limit the catch-up on release.
                if args.brake and policy=='LIVE' and ctl.token_used and stage_name in ('HOLD','RECHECK','STOP') and hold_q is None:
                    if not catchup:target_before_hold=qcmd.copy()
                    hold_q=np.array(q)
                    qcmd=hold_q.copy()
                    ctl.log(t,'measured_hold',q=q)
                    catchup=12
                if stage_name=='MOVE' and catchup:
                    catchup-=1
                    if hold_q is not None:
                        anchor=hold_q
                        hold_q=None
                        ctl.log(t,'blend_resume',steps=12)
                    qcmd=anchor+(target_before_hold-anchor)*trace.smooth((12-catchup)/12)
                elif stage_name=='MOVE':
                    if progress<240:
                        progress+=1
                        qcmd=trace.command(paths,'APPROACH',progress*2.5/240)[0]
                    elif progress<276:
                        progress+=1
                    elif progress<516:
                        stage_name='RETURN'
                        progress+=1
                        qcmd=trace.command(paths,'APPROACH',(516-progress)*2.5/240)[0]
                    else:stage_name='FINISH'
                elapsed=(time.perf_counter_ns()-now)/1000
                if stage_name!=prev:
                    prev=stage_name
                    print(name,policy,t,stage_name,reason,progress,*(round(x,3) for x in sample['rails']),flush=True)
                csvlog.writerow([name,case['variant'],policy,t,stage_name,reason,ctl.stable,ctl.revision,dispatch,progress,shift,
                    *sample['xyz'],*sample['axis'],*sample['rails'],*sample['clamps'],sample['pad'],
                    int(sample['locks']==dict(torch_flange=True,torch_rack=False,gripper_flange=False,gripper_rack=True)),
                    sample['clear'],*tcp,*q,actual,fk,int(packet is not None),elapsed,*qcmd])
                if capture and t%6==0:
                    camera_at(t)
                    app.update()
                    app.update()
                    path=args.out/'frames'/f'{fc:05d}.png'
                    capture(viewport,str(path))
                    for _ in range(75):
                        app.update()
                        if _finished_png(path):break
                        time.sleep(.004)
                    if not _finished_png(path):raise RuntimeError(f'missing capture {path}')
                    framelog.writerow([fc,name,policy,t])
                    fc+=1
            prior_shift=shift
            stream.flush()
            output.flush()
            report['trials'].append(dict(trace=name,policy=policy,final=stage_name,progress=progress,
                                         events=ctl.history))
            print('END',name,policy,stage_name,progress,flush=True)
    report.update(physics=stepper.diagnostics(),frame_count=fc,cases_sha256=hashlib.sha256(CASES.read_bytes()).hexdigest())
    world.pause()

def plan(args):
    cases=json.loads(CASES.read_bytes())
    if hashlib.sha256(CASES.read_bytes()).hexdigest()!='6cebe398ca9d0af6ea57bbe659b43aafa2578da6ea4860e6409cdec0fa31dba1':
        raise RuntimeError('cohort hash changed')
    if args.mode=='all':
        return [(case,p) for i,case in enumerate(cases)for p in (('P','LIVE')if i%2==0 else ('LIVE','P'))]
    item=next(c for c in cases if c['trace']=='S4_006')
    if args.mode=='mid':
        return [(dict(item,trace='MID',variant='MID',change=95,negative_rx=None),'LIVE')]
    if args.mode=='extra':
        return [(dict(item,trace=k,variant=k,change=95 if k=='MID' else 6,negative_rx=None),p)
                for k in ('N_01','MID','LOST','STUCK','MIDLOST') for p in ('P','LIVE')]
    return [(item,p)for p in ('P','LIVE')]

def stimulus(c,t):
    if c['trace'] in ('N_01','LOST','MIDLOST') or t<c['change']:return 0.
    distance=14.
    a=min(1.,(t-c['change']+1)/32)
    b=0. if c['trace']=='STUCK' else min(1.,max(0.,(t-240)/90))
    return distance*(a-b*b*(3-2*b))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--mode',choices=('pilot','all','extra','mid','seam'),default='pilot')
    ap.add_argument('--brake',action='store_true',help='Use measured-pose hold and 12-step blend on resumption')
    ap.add_argument('--capture',action='store_true')
    args=ap.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':1280,'height':720,
           'disable_viewport_updates':not args.capture,'extra_args':['--/app/useFabricSceneDelegate=false']})
    report=dict(capture=args.capture,mode=args.mode,brake=args.brake,controller='LIVE-v2',real_hardware=False,arc=False)
    error=2
    try:
        run(app,args,None,report)
        (args.out/'complete.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=lambda x:x.tolist()))
        print('PHYSICS_COMPLETE',report['physics'],flush=True)
        error=0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=error)
    raise SystemExit(error)
