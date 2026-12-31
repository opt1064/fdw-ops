"""Independent postflight for roll-forming to AMR. Standard library only.

Usage: python tests/audit_transfer.py /path/to/result
Writes JSON to stdout and never modifies simulator outputs.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path


HZ=120
SEGMENTS=(("INFEED_SETTLE",120), ("INFEED_EXTEND",600), ("INFEED_LOWER",600),
          ("INFEED_RETRACT",360), ("SUPPLY_TRANSPORT",3396), ("SUPPLY_DOCK",120))
N=sum(n for _,n in SEGMENTS)
LABELS=("FrontLeft","FrontRight","RearLeft","RearRight")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def vector(a,n,positive=False):
    require(isinstance(a,list) and len(a)==n and
            all(type(v) in (float,int) and math.isfinite(v) and (not positive or v>=0) for v in a),
            "invalid vector")
    return a


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def cross(a,b):
    return [a[i-2]*b[i-1]-a[i-1]*b[i-2] for i in range(3)]


def sled(values):
    v=vector(values,4,True)
    return sum(v[:2]),sum(v[2:])


def verify(report,rows):
    """Use the physical measurements only; regenerate sequencing and independent transfer checks."""
    require(report["status"]=="PASSED_SIMULATED_SUPPLY" and report["errors"]==[], "run failed")
    ph=report["physics"]
    require(ph["physics_step_backend"]=="direct_physx_simulate_fetch" and
            ph["manual_step_failed"] is False and ph["completed_physics_steps"]==N
            and report["recorded_steps"]==N and report["dt_s"]==1/HZ and len(rows)==N, "physics count")
    fixture=report["fixture"]
    mass=report["mass_kg"]
    require(math.isfinite(mass) and mass>0 and mass==fixture["mass_kg"] and
            math.isclose(mass,report["measured_mass_kg"],rel_tol=1.e-4), "invalid mass")
    require(fixture["block_path"]=="/World/TUBE_01" and fixture["pipe_attachment"] is False and
            fixture["pipe_pose_writes_during_test"] is False and report["shell_pose_writes_during_physics"]==0,
            "invalid body identity or attachment")
    require(fixture["support_paths"]==["/World/Infeed/"+v for v in LABELS] and
            fixture["target_support_paths"]==["/World/Carrier/Cradle/"+v for v in LABELS], "support identities")
    dock=vector(report["mobile_seat_m"],3)
    origin=[-11.26,-5.20,dock[2]]
    require(math.dist(dock[:2],[-1.08,0.])<1.e-5, "invalid docking location")
    required=[(phase,j/n) for phase,n in SEGMENTS for j in range(1,n+1)]
    front=[]; rear=[]
    first_amr=last_fork=None
    roll=[]
    err=[]
    callbacks=0
    max_step=max_yaw_error=0.
    previous=vector(report["shell_start_m"],3)
    require(math.dist(previous,[-10.08,-5.2,dock[2]+.17])<.005, "bad registration")
    route_length=0.
    previous_mobile=origin
    for i,(row,(phase,u)) in enumerate(zip(rows,required),1):
        require(row["phase"]==phase and row["step"]==i and abs(row["time_s"]-i/HZ)<1.e-8 and
                abs(row["u"]-u)<1.e-8, "clock mismatch")
        require(type(row["callbacks"]) is int and row["callbacks"]>=callbacks, "invalid PhysX callback count")
        callbacks=row["callbacks"]
        p=vector(row["center_m"],3)
        c=vector(row["cradle_m"],3)
        f=vector(row["infeed_m"],3)
        a=vector(row["axis"],3)
        m=[vector(v,4) for v in row["body_pose"]]
        require(len(m)==4 and m[-1]==[0,0,0,1], "invalid pose")
        x,y,z,pos=[list(axis)[:3] for axis in zip(*m)]
        require(math.dist(pos,p)<1.e-7 and math.dist(y,a)<1.e-7 and math.dist(cross(x,y),z)<1.e-6 and
                max(abs(math.hypot(*v)-1.) for v in [x,y,z])<1.e-7 and abs(dot(x,y))<1.e-6, "pose mismatch")
        theta=row["yaw_rad"]
        direction=[-math.sin(theta),math.cos(theta),0.]
        require(math.isfinite(theta) and math.dist(direction,y)<math.radians(2), "tube yaw error")
        max_yaw_error=max(max_yaw_error,math.degrees(2*math.asin(math.dist(direction,y)/2)))
        roll.append(math.degrees(math.atan2(dot(z,[math.cos(theta),math.sin(theta),0.]),z[2])))
        require(abs(roll[-1]-row["roll_deg"])<.001, "measured roll mismatch")
        if phase.startswith("INFEED"):
            require(math.dist(c,origin)<.001,"carrier moved before pickup")
        else:
            require(abs(c[2]-dock[2])<.001 and (-11.261<=c[0]<=-1.079 and -5.201<=c[1]<=.001) and
                    min(abs(c[0]+11.26),abs(c[1]))<.001, "carrier outside aisle")
        max_step=max(max_step,math.dist(p,previous))
        require(max_step<=1.55/HZ, "tube discontinuity")
        previous=p
        route_length+=math.dist(c[:2],previous_mobile[:2])
        previous_mobile=c
        err.append(math.dist(p,f if f[2]>c[2] else c))
        require(err[-1]<.005 and row["other_n"]>=0 and row["other_n"]<=.01 and
                max(vector(row["pads_n"],2,True))<=.01, "seat or foreign contact mismatch")
        fork,vehicle=sled(row["infeed_n"]),sled(row["cradle_n"])
        if min(vehicle)>.01 and first_amr is None:first_amr=i
        if max(fork)>.01:last_fork=i
        require(not (max(fork)>.01 and f[2]<c[2]-.005) and
                not (max(vehicle)>.01 and f[2]>c[2]+.005), "contact on an out-of-range fixture")
        if phase in ("INFEED_SETTLE","INFEED_EXTEND") and i>12:
            require(min(fork)>.01 and max(vehicle)<=.01, "missing fork support")
        if phase in ("INFEED_RETRACT","SUPPLY_TRANSPORT","SUPPLY_DOCK"):
            require(min(vehicle)>.01 and max(fork)<=.01, "missing carrier support")
        front.append(fork[0]+vehicle[0]);rear.append(fork[1]+vehicle[1])
    require(callbacks>0 and math.dist(c,dock)<.001 and math.dist(p,dock)<.003, "missing docking")
    require(first_amr is not None and last_fork is not None and 720<first_amr<=1320
            and 720<last_fork<=1320, "unexpected handoff timing")
    require(abs(route_length-15.38)<.02, "carrier route length")
    windows=[(sum(front[j:j+12])/12,sum(rear[j:j+12])/12) for j in range(12,N-11)]
    min_mean=min(map(sum,windows))
    require(min_mean>=.8*9.81*mass and min(map(min,windows))>=.01, "insufficient support under weight")
    require(math.isclose(report["first_both_amr_s"],first_amr/HZ,abs_tol=1.e-7)
            and math.isclose(report["last_fork_contact_s"],last_fork/HZ,abs_tol=1.e-7)
            and math.isclose(report["min_100ms_normal_sum_N"],min_mean,abs_tol=1.e-6)
            and math.isclose(report["max_abs_roll_deg"],max(map(abs,roll)),abs_tol=.001),
            "summary disagrees with measurement")
    return dict(verified=True,steps=N,clock_s=N/HZ,mass_kg=mass,
                initial_center_m=report["shell_start_m"],first_contact_both_amr_s=first_amr/HZ,
                last_loaded_fork_s=last_fork/HZ,min_100ms_normal_N=min_mean,
                min_travelling_amr_saddle_N=min(min(front[1680:]),min(rear[1680:])),
                min_front_or_rear_normal_N_after_settling=min(min(front[12:]),min(rear[12:])),
                final_fork_N=sum(fork),final_amr_N=sum(vehicle),final_amr_front_N=vehicle[0],
                final_amr_rear_N=vehicle[1], route_length_m=route_length, final_center_m=p,
                max_abs_roll_deg=max(map(abs,roll)),final_roll_deg=roll[-1],max_axis_deg=max_yaw_error,
                peak_step_mm=max_step*1000,peak_seat_offset_mm=max(err)*1000,final_seat_offset_mm=err[-1]*1000,
                scope="Single shell, prescribed vehicle and fork. V-saddle normal magnitudes, not vertical forces.")


def replay(root):
    root=Path(root)
    report=json.loads((root/"transfer.json").read_bytes())
    source=(root/"transfer.jsonl").read_bytes()
    sha=hashlib.sha256(source).hexdigest()
    require(report["raw_sha256"]==sha, "raw trace digest")
    rows=[json.loads(line) for line in source.splitlines()]
    with (root/"transfer.csv").open(encoding="utf8",newline="") as stream:
        records=list(csv.DictReader(stream))
    require(len(records)==len(rows),"truncated CSV")
    for c,r in zip(records,rows):
        require(c["phase"]==r["phase"] and int(c["step"])==r["step"],"CSV identity")
        cvalues=[float(c[k]) for k in ("time_s","u","x_m","y_m","z_m","fork_front_N","fork_rear_N",
                 "amr_front_N","amr_rear_N","other_n","yaw_rad","axis_error_deg","roll_deg")]
        require(cvalues==[r["time_s"],r["u"],*r["center_m"],*sled(r["infeed_n"]),*sled(r["cradle_n"]),
                          r["other_n"],r["yaw_rad"],r["axis_error_deg"],r["roll_deg"]],"CSV mismatch")
    return dict(verify(report,rows),raw_sha256=sha)


if __name__=="__main__":
    print(json.dumps(replay(sys.argv[1]),indent=2,allow_nan=False))
