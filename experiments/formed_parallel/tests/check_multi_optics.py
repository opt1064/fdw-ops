"""Read-only, independent three-shell TCP and RGB postflight.

    python -B experiments/formed_parallel/tests/check_multi_optics.py raw

Requires NumPy and Pillow. No simulator, controller or detector imports.
Reconstruct the released skin from the solved section, recompute torch forward
kinematics and longitudinal standoff, then read every inspection pixel strip.
"""
import numpy as np
from PIL import Image
import argparse
import hashlib
import gzip
import json
import math
from pathlib import Path

HZ = 120
PHASES = (("CLEAR_RACK", 480), ("ABOVE_SEAM", 720), ("APPROACH", 300),
          ("PREFLOW", 120), ("WELD", 2400), ("POSTFLOW", 120), ("RETRACT", 360))
LOCKS = dict(torch_flange=True, torch_rack=False, gripper_flange=False, gripper_rack=True)
CENTER = (.16, .65, .1025)
HALF, GAP = .2625, .005
LIMITS = dict(max_seat_mm=3., max_center_drift_mm=2., max_basis_chord=.01,
              max_axis_deg=1., max_initial_roll_deg=20., max_endpoint_error_mm=1.,
              max_lateral_mm=1., max_gap_deviation_mm=1., max_tip_error_mm=2.,
              max_tilt_deg=3., min_step_mm=-.05, max_step_mm=1.,
              min_clamp_n=1., min_saddle_n=.01, max_pad_n=.01,
              max_fk_tcp_error_mm=1., max_joint_step_deg=1.)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    require(type(x) in (float, int) and math.isfinite(x), "invalid numeric field")
    return x


def vector(x, length=3):
    require(isinstance(x, list) and len(x) == length, f"expected {length}-vector")
    return tuple(map(number, x))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def registration(raw):
    require(isinstance(raw, list) and len(raw) == 4, "invalid workpiece frame")
    rows = [vector(row, 4) for row in raw]
    x, y, z, center = tuple(zip(*rows[:3]))
    require(rows[3] == (0., 0., 0., 1.) and math.dist(cross(x, y), z) <= 1.e-6
            and all(abs(math.hypot(*v)-1.) < 1.e-6 for v in (x, y, z))
            and abs(dot(x, y)) < 1.e-6, "non-rigid or reflected workpiece frame")
    require(math.dist(center, CENTER)*1000 <= LIMITS["max_seat_mm"]
            and y[1] >= math.cos(math.radians(LIMITS["max_axis_deg"]))
            and z[2] >= math.cos(math.radians(LIMITS["max_initial_roll_deg"])),
            "invalid fixture registration")
    return center, (x, y, z)


def crx_tcp(q):
    """Reduced CRX-10iA chain from the USD link offsets, units m/rad.

    Shoulder height .245, upper arm and forearm .540 each, wrist offset
    -.150, flange .160 plus straight torch .250. J6 spins about the wire.
    """
    j1, j2, j3, j4, j5, _ = q
    a = j2-j3
    c, s = math.cos, math.sin

    def world(x, y, z):
        radial = c(a)*x+s(a)*z
        return (c(j1)*radial-s(j1)*y, s(j1)*radial+c(j1)*y, -s(a)*x+c(a)*z)

    axis = world(c(j5), s(j4)*s(j5), c(j4)*s(j5))
    wrist = world(.540, -.150*c(j4), .150*s(j4))
    elbow = (.540*s(j2)*c(j1), .540*s(j2)*s(j1), .245+.540*c(j2))
    tip = tuple(e+w+.410*d for e, w, d in zip(elbow, wrist, axis))
    return tip, axis


def command(elapsed):
    # Integrate the linear start and stop ramps from elapsed arc ticks.
    t = min(20., max(0., elapsed/HZ))
    blend = (min(t, .6)**2 - max(t-19.4, 0.)**2)/1.2
    return .525*(blend+max(t-.6, 0.))/19.4-HALF


def observe(row, phase, tick, prior_q):
    require(row["phase"] == phase and row["arc"] is (phase == "WELD"), "phase/arc mismatch")
    require(abs(number(row["time_s"])-tick/HZ) <= 1.e-9, "missing, repeated or reordered tick")
    require(number(row["fixture_rad"]) == 0 and number(row.get("sleeve_rad", 0)) == 0
            and "desired_angle_rad" not in row, "fixture or sleeve rotation")
    target = command(tick-1620)
    require(abs(number(row["target_y_m"])-target) <= 1.e-7, "wrong axial command")
    locks = row["locks"]
    require(isinstance(locks, dict) and locks.keys() == LOCKS.keys()
            and all(locks[k] is v for k, v in LOCKS.items()), "tool lock loss")
    clamps = vector(row["clamp_n"], 4)
    rails = vector(row["source_n"], 4)
    pads = vector(row["pads_n"], 2)
    support = min(sum(rails[:2]), sum(rails[2:]))
    require(min(rails+pads) >= 0 and min(clamps) >= LIMITS["min_clamp_n"]
            and support >= LIMITS["min_saddle_n"] and max(pads) <= LIMITS["max_pad_n"],
            "loss of clamp, saddle support or gripper clearance")
    for key, upper in (("mount_error_m", .002), ("mount_error_rad", .02), ("display_error_m", .0001)):
        require(0 <= number(row[key]) < upper, f"invalid {key}")
    q = vector(row["q_rad"], 6)
    require(all(lo-.01 <= math.degrees(v) <= hi+.01 for v, lo, hi in
                zip(q, (-190, -179.9, -71, -190, -179.9, -225), (190, 179.9, 251, 190, 179.9, 225))),
            "joint out of range")
    if prior_q:
        require(max(math.degrees(abs(a-b)) for a, b in zip(q, prior_q)) <= LIMITS["max_joint_step_deg"],
                "joint discontinuity")
    tcp, direction = vector(row["tcp_m"]), vector(row["direction"])
    fk, axis = crx_tcp(q)
    logged_fk = vector(row["fk_tcp_m"])
    discrepancy = math.dist(tcp, logged_fk)
    require(abs(math.hypot(*direction)-1.) <= .0001 and math.dist(direction, axis) < .01
            and math.dist(fk, logged_fk) < 1.e-6
            and math.dist(tcp, fk)*1000 < LIMITS["max_fk_tcp_error_mm"]
            and 0 <= number(row["fk_tcp_error_m"]) < .001
            and abs(row["fk_tcp_error_m"]-discrepancy) <= 1.e-9, "joint/TCP feedback mismatch")
    return q, tcp, direction, target, discrepancy, min(clamps), support


def audit(doc, crown_z, part, attempt):
    require(doc["part"] == part and type(doc["attempt"]) is int and doc["attempt"] == attempt,
            "part or attempt mismatch")
    result, samples = doc["result"], doc["samples"]
    require(result["pipe_path"] == "/World/"+part and result["retained_original_bead"] is (attempt == 2)
            and result["prescribed_rotation"] is False and result["path"] == "axial butt joint",
            "unexpected result identity or process")
    require(isinstance(samples, list) and len(samples) == sum(n for _, n in PHASES), "expected 4500 samples")
    tick, q = 0, None
    y, gap, lateral, tilt, error, fixed, normals = [], [], [], [], [], [], []
    max_center = max_basis = max_fk = 0.
    min_clamp = min_support = math.inf
    digest = hashlib.sha256()
    for phase, count in PHASES:
        for _ in range(count):
            row = samples[tick]
            tick += 1
            try:
                q, tcp, wire, target, fk_error, clamp, support = observe(row, phase, tick, q)
                center, basis = registration(row["body_pose"])
                if tick == 1:
                    initial, axes = center, basis
                max_center = max(max_center, math.dist(center, initial))
                max_basis = max(max_basis, *(math.dist(v, w) for v, w in zip(basis, axes)))
                require(max_center*1000 <= LIMITS["max_center_drift_mm"]
                        and max_basis <= LIMITS["max_basis_chord"], "workpiece registration drift")
                max_fk, min_clamp, min_support = max(max_fk, fk_error), min(min_clamp, clamp), min(min_support, support)
                if phase != "WELD":
                    continue
                digest.update(repr((q, tcp, center, basis)).encode("ascii"))
                normal = basis[2]
                delta = tuple(p-c for p, c in zip(tcp, center))
                x, along, height = (dot(delta, v) for v in basis)
                standoff = height-crown_z
                require(math.dist(vector(row["surface_m"]),tuple(c+b*along+n*crown_z
                        for c,b,n in zip(center,basis[1],normal)))<1.e-7 and
                        math.dist(vector(row["normal"]),normal)<1.e-7, "arc off joint")
                angular = math.degrees(math.atan2(math.hypot(*cross(normal, wire)), -dot(normal, wire)))
                offset = math.hypot(x, along-target, height-crown_z-GAP)
                require(abs(x)*1000 < LIMITS["max_lateral_mm"]
                        and abs(standoff-GAP)*1000 <= LIMITS["max_gap_deviation_mm"]
                        and angular < LIMITS["max_tilt_deg"] and offset*1000 < LIMITS["max_tip_error_mm"],
                        "missed seam, wrong standoff or tilt")
                if y:
                    require(LIMITS["min_step_mm"] <= (along-y[-1])*1000 <= LIMITS["max_step_mm"],
                            "axial reversal or skipped section")
                if normals:
                    require(math.dist(normal, normals[0]) <= LIMITS["max_basis_chord"], "roll during welding")
                v0 = tuple(p-c for p, c in zip(tcp, initial))
                fixed.append(math.hypot(dot(v0, axes[0]), dot(v0, axes[2])-crown_z-GAP))
                y.append(along)
                gap.append(standoff)
                lateral.append(abs(x))
                tilt.append(angular)
                error.append(offset)
                normals.append(normal)
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                raise ValueError(f"tick {tick}, {phase}: {exc}") from exc
    require(1000*max(abs(y[0]+HALF), abs(y[-1]-HALF)) <= LIMITS["max_endpoint_error_mm"],
            "incomplete edge-to-edge coverage")
    steps = [(b-a)*1000 for a, b in zip(y, y[1:])]
    drift = max(math.dist(n, normals[0]) for n in normals)
    measured = dict(arc_samples=len(y), start_mm=1000*y[0], end_mm=1000*y[-1], stroke_mm=1000*(y[-1]-y[0]),
                    min_gap_mm=1000*min(gap), max_gap_mm=1000*max(gap), max_cross_mm=1000*max(lateral),
                    max_tilt_deg=max(tilt), max_step_mm=max(steps), max_error_mm=1000*max(error),
                    max_normal_drift_deg=math.degrees(2*math.asin(drift/2)), max_fk_tcp_error_mm=max_fk*1000)
    for key, value in measured.items():
        require(abs(number(result[key])-value) <= 1.e-6, f"summary mismatch: {key}")
    return dict(samples=tick, **measured, min_step_mm=min(steps), max_fixed_line_error_mm=max(fixed)*1000,
                max_center_drift_mm=max_center*1000, max_basis_chord=max_basis,
                min_clamp_n=min_clamp, min_saddle_n=min_support, motion_sha256=digest.hexdigest())


def skin(bend):
    cfg, row = bend['config'], bend['steps'][-1]
    require(not row['tool'] and row['phase']=='UNLOAD' and
            abs(cfg['width']*.0005-HALF) < 1.e-9, 'not a free shell')
    p = np.asarray(row['xy'],float)
    segments = np.diff(p,axis=0)
    q = np.arctan2(segments[:,1],segments[:,0])
    a = np.r_[0., .5*(q[:-1]+q[1:]), q[-1]]
    n = np.column_stack((np.sin(a),-np.cos(a)))
    rings = []
    for side,end in [(1,-1),(1,1),(-1,1),(-1,-1)]:
        xz = (p + side*.5*cfg['t']*n)*.001
        right = np.column_stack([xz[:,0],np.full(len(p),end*HALF),xz[:,1]])
        rings.append(np.vstack((right[:0:-1]*[-1.,1.,1.],right)))
    vertices = np.vstack(rings).astype('<f4')
    left, right = vertices[[0,2*(len(p)-1)]].astype(float)
    opening = (right[0]-left[0])*1000
    height = float(left[2])
    require(.048<height<.060 and 0.<opening<7. and
            abs(opening-bend["summary"]["residual_outer_gap_mm"])<.00001,"invalid outer opening")
    return dict(profile_sha256=hashlib.sha256(vertices.tobytes()).hexdigest(),
                outer_opening_mm=float(opening), joint_midpoint_local_m=[0.,0.,height])


def rigid(m):
    p = np.asarray(m, float)
    require(p.shape==(4,4) and np.isfinite(p).all()
            and np.allclose(p[3],[0,0,0,1]) and np.linalg.det(p[:3,:3])>.99999
            and np.allclose(p[:3,:3].T@p[:3,:3],np.eye(3),atol=1.e-6), "bad calibration pose")
    return p


def image_measures(rgb, cal, crown_z):
    require(rgb.shape==(540,960,3) and rgb.dtype==np.uint8 and cal['size_px']==[960,540],
            "wrong image shape")
    frame, pipe = rigid(cal['camera_to_scene']), rigid(cal['measured_pipe_pose_m'])
    require(cal["focal_length_mm"]==31. and abs(number(cal['focal_px'])-31.*960/20.955)<.001
            and math.dist(pipe[:3,1],frame[:3,0])<.002, 'camera scale or longitudinal axis')
    origin = frame[:3,3]-pipe[:3,3]
    ray = pipe[:3,:3].T @ origin
    view = math.degrees(math.atan2(ray[0],ray[2]))
    require(abs(view)<81. and abs(view-number(cal["axis_angle_deg"]))<.00001, "occluded seam")
    optical = np.linalg.solve(frame,pipe)
    local = np.array([np.zeros(525), np.arange(-262,263)*.001,
                      np.full(525,crown_z+.001),np.ones(525)])
    u,v,z,_ = optical @ local
    f = cal['focal_px']/(-z)
    px, py = 479.5+u*f, 269.5-v*f
    require(max(z)<-.01 and min(np.diff(px))>=1. and min(px)>=24. and max(px)<=935.
            and min(py)>=24. and max(py)<=515., "joint outside usable FoV")
    x,y = np.rint([px,py]).astype(int)
    mask = []
    wall = 0
    for i,j in zip(x,y):
        band = rgb[j-4:j+5,i].astype(float)
        r,g,b = band.T
        mask.append(not any((r>80)&(r>g*1.16)&(g>b*1.15)&(r-b>38)))
        r,g,b = rgb[j+10:j+20,i].astype(float).T
        wall += int(any((b-r>14)&(g-r>12)))
    require(sum(mask)<=.4*525 and wall>=.94*525, "unusable image")
    intervals=[]
    begin=None
    for k,absent in enumerate([*mask,False]):
        if absent and begin is None:
            begin=k
        if not absent and begin is not None:
            if k-begin>=2:
                intervals.append([begin,k])
            begin=None
    return dict(gap_mm=sum(b-a for a,b in intervals),missing_intervals_mm=intervals,
                detected_copper_samples=525-sum(mask),wall_samples=wall,
                sample_begin_px=[int(x[0]),int(y[0])],sample_end_px=[int(x[-1]),int(y[-1])])


def inspect_images(report, c, directory, edge):
    scan = c['scan']
    rows = scan['observations']
    ticks = [1,901,1801,2701,3600]
    require(scan["valid"] is True and [r['tick'] for r in rows]==scan['sample_ticks']==ticks
            and scan['measured_length_mm']==525 and scan['visual_seam_rotation'] is False,
            'missing optical acquisition')
    require(c['calibration']==rows[0]['calibration'] and len(list(directory.glob('*.png')))==5,
            "unexpected exposure count or calibration")
    files=[]
    for i,r in enumerate(rows):
        cal = r['calibration']
        require(all(r[k]==c[k] for k in ['part_id','pipe_path','attempt']) and r['image_index']==i
                and cal['camera_path']==report['station']['camera_path']
                and all(cal[k]==v for k,v in edge.items())
                and all(cal[k]==c['calibration'][k] for k in ["camera_to_scene","focal_px"]),
                "image identity mismatch")
        src = directory/f"{i:05}.png"
        with Image.open(src) as im:
            rgb = np.asarray(im)
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        require(digest==r["rgb_sha256"], "RGB digest mismatch")
        m = image_measures(rgb,cal,edge["joint_midpoint_local_m"][2])
        require(all(r[k]==v for k,v in m.items()), "RGB result mismatch")
        files.append(dict(file=src.relative_to(directory.parents[2]).as_posix(),tick=r['tick'],
                          rgb_sha256=digest,**m))
    gaps = [im['gap_mm'] for im in files]
    gap = sorted(gaps)[2]
    score = max(0.,1.-gap/100.)
    grade, rack = (('PASS','SHIPPING') if score>=.85 else
                   ('REWORK','REWELD') if score>=.65 else ('FAIL','REJECT'))
    decision = c['decision']
    require(max(gaps)-min(gaps)<=4 and gap==scan['gap_mm'] and score==scan['score']==decision['score']
            and decision['valid'] is True and decision['part_id']==c['part_id']
            and decision['verdict']==grade and decision['rack']==rack
            and decision['attempt']==c['attempt'] and decision['pipe_path']==c['pipe_path']
            and decision['release_eligible'] is (grade=='PASS'), "grade or identity mismatch")
    return dict(gap_mm=gap, score=score, verdict=grade, destination=rack, observations=files)


def timeline(report, c, directory, cycle):
    """Use the simulator callback stream, not scene times or viewer frames."""
    sequence=report["sequence"]
    j,=[i for i,s in enumerate(sequence) if s["group"]=="VISION" and s["cycle"]==cycle]
    k=next(i for i,s in enumerate(sequence) if s["group"]=="SORT" and s["cycle"]==cycle)
    v,s = sequence[j],sequence[k]
    require(v["phase"]=="RGB_SCAN" and v["end"]-v["begin"]==3600
            and v["end"]==c["scan_step"]<=s["begin"] and j<k
            and all((p["part_id"],p["attempt"])==(c["part_id"],c["attempt"]) for p in [v,s]),
            "sort scheduled with missing, stale, or foreign scan")
    result=dict(scan_complete_physics_step=c["scan_physics_step"],
                sort_first_plan_step=s["begin"]+1, physics_replayed=False)
    require(directory.is_dir(),"raw phase streams required for camera and sort timing")
    samples={r["tick"]:r for r in c["scan"]["observations"]}
    acquired=[]
    with gzip.open(directory/f"{j:04}.jsonl.gz","rt",encoding="utf8") as fp:
        count=0
        for count,line in enumerate(fp,1):
            step=json.loads(line)
            forces=vector(step["target_n"],4)
            require(step["group"]=="VISION" and abs(number(step["time_s"])*HZ-(v["begin"]+count))<1.e-6
                    and min(sum(forces[:2]),sum(forces[2:]))>.01
                    and max(vector(step["pads_n"],2))<=.01
                    and step["wall_step"]==c["scan_physics_step"]-3600+count,
                    "missing inspection support or clock discontinuity")
            if count in samples:
                cal=samples[count]["calibration"]
                require(np.allclose(rigid(step["body_pose"]),rigid(cal["measured_pipe_pose_m"]),
                                    rtol=0.,atol=1.e-8), "wrong pose at exposure")
                acquired.append(step["wall_step"])
    require(count==3600 and len(acquired)==5, "truncated camera interval")
    with gzip.open(directory/f"{k:04}.jsonl.gz","rt",encoding="utf8") as fp:
        start=json.loads(next(fp))
    require(start["group"]=="SORT" and start["wall_step"]>acquired[-1]
            and abs(number(start["time_s"])*HZ-result["sort_first_plan_step"])<1.e-6,
            "sort began before scan")
    result.update(physics_replayed=True,acquisition_physics_steps=acquired,
                  sort_first_physics_step=start["wall_step"])
    return result



# This prescribes which labelled sheet is being tested. The grade is computed
# from the observed pixels before checking the requested outcomes.
ORDER = (("TUBE_01",1), ("TUBE_02",1), ("TUBE_03",1), ("TUBE_01",2))
GAPS_MM = {"TUBE_01":22, "TUBE_02":0, "TUBE_03":65}


def arc_timing(report, c, directory, cycle):
    """Tie each arc sample to the corresponding physics stream and material pose."""
    (idx, arc), = [(i,s) for i,s in enumerate(report['sequence'])
                    if s["cycle"]==cycle and s["group"]=="TRACE" and s['phase']=="WELD"]
    require((arc['part_id'],arc['attempt'])==(c['part_id'],c['attempt']) and
            arc['end']-arc['begin']==2400, "wrong arc identity or duration")
    rows = [r for r in c['weld_samples'] if r['arc']]
    start = None
    with gzip.open(directory/f"{idx:04}.jsonl.gz","rt",encoding="utf8") as fp:
        for n,(line,r) in enumerate(zip(fp,rows,strict=True),1):
            step=json.loads(line)
            if n==1:
                start=step['wall_step']
            require(step['group']=="TRACE" and
                    abs(number(step['time_s'])*HZ-(arc['begin']+n))<1.e-6
                    and step["wall_step"]==start+n-1
                    and all(r[k]==step[k] for k in
                        ("phase","body_pose","q_rad","source_n","clamp_n","pads_n","locks"))
                    and math.dist(vector(step["torch_tcp_m"]),vector(r["tcp_m"]))<.0001,
                    "wrong workpiece, discontinuous motion or mismatched feedback during arc")
    require(start is not None and len(rows)==2400,"missing arc trace")
    return dict(arc_first_physics_step=start,arc_last_physics_step=start+len(rows)-1)


def verify_profile(raw, report):
    data = (raw/'bend.json').read_bytes()
    bend = json.loads(data)
    edge = skin(bend)
    parts = list(GAPS_MM)
    require([f['block_path'] for f in report['fixtures']] == ['/World/'+p for p in parts]
            and [r['part_id'] for r in report['forming']['runs']]==parts,
            'missing or reordered rolled workpiece')
    require(all(report['seam'][k]==v for k,v in edge.items()), "wrong seam registration")
    for f, run in zip(report['fixtures'],report['forming']['runs']):
        info = run['info']
        require(f['profile_sha256']==info['profile_sha256']==edge['profile_sha256']
                and info['bend_sha256']==hashlib.sha256(data).hexdigest()
                and info['parts']==[f['block_path']]
                and abs(f['mass_kg']-bend['summary']['mass_kg'])<1.e-6
                and abs(info['mass_kg']-f['mass_kg'])<1.e-6,
                "new profile, workpiece mass or unregistered forming trace")
    return edge


def allocation(slot_by_part, part, attempt, rack, actual_slot):
    """Replay rack use, including withdrawal of the original REWELD shell."""
    if attempt==2:
        require(slot_by_part.get(part)=='REWELD', "no matching original repair part")
        del slot_by_part[part]
    occupied=set(slot_by_part.values())
    dst="SHIPPING2" if rack=="SHIPPING" and "SHIPPING" in occupied else rack
    require(part not in slot_by_part and dst not in occupied and dst==actual_slot,
            "wrong slot, duplicate placement, or rework identity loss")
    slot_by_part[part]=dst


def check_pass(raw, source, report, cycle, c, edge):
    part,attempt=ORDER[cycle-1]
    scan=c['scan']
    require(c["part_id"]==scan["part_id"]==part and c["attempt"]==scan["attempt"]==attempt
            and c["pipe_path"]==scan["pipe_path"]=="/World/"+part,"wrong workpiece or attempt")
    path=raw/f'pass_{cycle}.json'
    payload=path.read_bytes()
    doc=json.loads(payload)
    result=doc['result']
    require(doc['samples']==c['weld_samples'] and result==c['welding']
            and report['seam']==result['seam'],"inconsistent line and weld records")
    gap=GAPS_MM[part]
    require(result['bead_sections']==(525-gap if attempt==1 else gap)
            and result['bead_total_sections']==(525-gap if attempt==1 else 525)
            and result['synthetic_gap_mm']==(gap if attempt==1 else 0),
            "unrecorded synthetic defect or changed restoration mask")
    height=edge['joint_midpoint_local_m'][2]
    registration(c['seam_registration'])
    pose=rigid(c['seam_registration'])
    a=c['alignment']['CLEAR_RACK']
    require(c['seam_registration']==a['pose'] and a['torch_gap_m']==GAP
            and all(a[k]==v for k,v in edge.items()),"clamped alignment mismatch")
    for endpoint,axial in [('start_world_m',-HALF),('end_world_m',HALF)]:
        require(math.dist(a[endpoint],(pose@[0.,axial,height,1.])[:3])<1.e-7,"endpoint registration")
    weld=audit(doc,height,part,attempt)
    optical=inspect_images(report,c,source.with_suffix('.rgb')/f'{cycle:02}'/'sensor',edge)
    directory=source.with_suffix('.ticks')
    timing=timeline(report,c,directory,cycle)
    timing.update(arc_timing(report,c,directory,cycle))
    require(timing['arc_last_physics_step']<timing['acquisition_physics_steps'][0],
            "inspection began before welding")
    return dict(cycle=cycle,part_id=part,attempt=attempt,pipe_path=c['pipe_path'],slot=c['slot'],
                pass_file=path.name,pass_sha256=hashlib.sha256(payload).hexdigest(),
                welding=weld,inspection=optical,timing=timing)


def replay(root):
    raw=Path(root)
    source,=raw.glob("formed_line_*.json")
    report=json.loads(source.read_bytes())
    require(report['status']=='PASSED_SIMULATED_FORMED_PARALLEL' and report['errors']==[]
            and len(report['cycles'])==4 and report['synthetic_gaps_mm']==GAPS_MM
            and report['rotation_commanded'] is False and report['longitudinal_seam'] is True,
            'wrong or incomplete production run')
    edge=verify_profile(raw,report)
    slot_by_part={}
    passes=[]
    for i,c in enumerate(report['cycles'],1):
        result=check_pass(raw,source,report,i,c,edge)
        allocation(slot_by_part,c["part_id"],c["attempt"],result['inspection']['destination'],c['slot'])
        passes.append(result)
    require(report['occupancy']=={v:k for k,v in slot_by_part.items()}, "final slot mismatch")
    require(len({p['welding']['motion_sha256'] for p in passes})==4,"duplicate motion evidence")
    verdicts=[p['inspection']['verdict'] for p in passes]
    require(verdicts==['REWORK','PASS','FAIL','PASS'], "unexpected optical outcome")
    require(report["cycles"][0].get("rework_pickup") and
            passes[0]['timing']['sort_first_physics_step']<passes[3]['timing']['arc_first_physics_step'],
            "no verified repair pickup")
    return dict(verified=True,report=source.name,workpieces=3,attempts=4,
                arc_samples=sum(p['welding']['arc_samples'] for p in passes),
                image_count=sum(len(p['inspection']['observations']) for p in passes),
                verdicts=verdicts,occupancy=report["occupancy"],seam=edge,passes=passes,
                scope="Simulated TCP tracking, inspection and routing. No physical weld qualification.")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    print(json.dumps(replay(parser.parse_args().raw),indent=2,allow_nan=False))
