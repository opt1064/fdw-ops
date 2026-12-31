"""Read-only audit of one formed-line recording. No Isaac or control imports.

Usage: python tests/check_payload.py <run directory>
       python tests/check_payload.py --self-test

Nominal rows are cross-checked against the world stream. A held boundary
has separate physical samples in gates.jsonl. Body mass and mesh digest
were sampled at phase ends, not continuously. Forces are normal magnitudes.
The RGB decision itself requires the independent optical audit.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from itertools import groupby

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_bend


PART = 'TUBE_01'
BODY = '/World/' + PART
HZ = 120
WINDOW = 12
TORCH = dict(gripper_rack=True, gripper_flange=False, torch_rack=False, torch_flange=True)
GRIP = {k: not v for k, v in TORCH.items()}
PARKED = dict(gripper_rack=True, gripper_flange=False, torch_rack=True, torch_flange=False)
GRAB = ('APPROACH_OPEN SETTLE_ON_SUPPORT CLOSE_CONTACT LIFT CLEAR_BENCH CARRY '
        'HOLD_ABOVE_JIG LOWER OPEN_RELEASE REST_ON_JIG RETRACT_OPEN')
ORDER = {
    'SUPPLY': 'INFEED_SETTLE INFEED_EXTEND INFEED_LOWER INFEED_RETRACT SUPPLY_TRANSPORT SUPPLY_DOCK',
    'LOAD': GRAB,
    'COUPLE': 'CLAMP_CLOSE CLAMP_HOLD TO_GRIPPER_RACK DOCK_GRIPPER RELEASE_GRIPPER CLEAR_GRIPPER '
              'TO_TORCH DOCK_TORCH LOCK_TORCH LIFT_TORCH VERIFY_TORCH',
    'TRACE': 'CLEAR_RACK ABOVE_SEAM APPROACH PREFLOW WELD POSTFLOW RETRACT',
    'RETURN': 'LEAVE_SEAM OVER_RACK ALIGN_TORCH PARK_TORCH RELEASE_TORCH BACK_OFF '
              'OVER_GRIPPER ENGAGE_GRIPPER LOCK_GRIPPER EXTRACT RETURN_TO_PIPE',
    'RELEASE': 'UNCLAMP',
    'DELIVER': 'PICK_APPROACH PICK_CLOSE PICK_LIFT TO_AMR AMR_LOWER AMR_OPEN AMR_CLEAR '
               'TRANSPORT UNLOAD_APPROACH UNLOAD_CLOSE UNLOAD_LIFT TO_INSPECTION '
               'INSPECT_LOWER INSPECT_OPEN INSPECT_CLEAR',
    'CLEAR': 'WRIST_RESET', 'VISION': 'RGB_SCAN', 'SORT': GRAB,
}
GATES = {
    ('SUPPLY','SUPPLY_DOCK'): 'cradle_n', ('LOAD','RETRACT_OPEN'): 'source_n',
    ('COUPLE','VERIFY_TORCH'): 'source_n', ('TRACE','PREFLOW'): 'source_n',
    ('TRACE','POSTFLOW'): 'source_n', ('RELEASE','UNCLAMP'): 'source_n',
    ('DELIVER','AMR_CLEAR'): 'cradle_n', ('DELIVER','TRANSPORT'): 'cradle_n',
    ('CLEAR','WRIST_RESET'): 'target_n', ('VISION','RGB_SCAN'): 'target_n',
    ('SORT','RETRACT_OPEN'): 'rack',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, label, tol=1.e-7):
    require(np.shape(a) == np.shape(b) and np.allclose(a, b, atol=tol, rtol=0.), label)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nominal(plan):
    require([(s['group'], s['phase']) for s in plan] ==
            [(g, p) for g, phases in ORDER.items() for p in phases.split()], 'phase order')
    end = 0
    for s in plan:
        require((s['part_id'], s['attempt'], s['cycle']) == (PART, 1, 1)
                and type(s['end']) is int and s['end'] > s['begin'] == end
                and s['carrier'] in (None, 'A'), 'clock, attempt or part discontinuity')
        end = s['end']
    return end


def check_profile(root, rep):
    src = root/'bend.json'
    bend = read(src)
    free = audit_bend.verify(bend)
    fixture = audit_bend.verify_link(bend, rep)
    f = rep['fixture']
    form = read(root/'forming.json')
    info = form['info']
    link = info['continuity']
    require(rep['forming'] == form and info['parts'] == form['body_paths'] == [BODY]
            and f['block_path'] == BODY and rep['fixtures'] == [f]
            and f['pipe_attachment'] is False and f['pipe_pose_writes_during_test'] is False
            and info['physics_pose_writes'] == 0 and info['bend_sha256'] == digest(src)
            and fixture['profile_sha256'] == link['sha256'] == info['profile_sha256']
            and link['vertices'] == fixture['vertices'] == 964 and link['released_profile'] is True
            and link['max_point_discontinuity_m'] == 0 and 0 <= link['max_world_discontinuity_m'] <= 1.e-6,
            'forming records do not match workpiece')
    close(link['start_center_m'], rep['shell_start_m'], 'placement')
    close(info['mass_kg'], free['mass_kg'], 'formed mass')
    samples = form['samples']
    require([k for k,_ in groupby(samples, key=lambda s: s['sample']['phase'])] ==
            'SHEET BEND UNLOAD EXTRACT LOWER_TO_FORK HANDOFF'.split(), 'missing display stage')
    previous = 0
    for i, record in enumerate(samples):
        v = record['sample']
        j = v['bend_index']
        require(record['frame'] == i and previous <= j < len(bend['steps'])
                and v['handoff'] == (i == len(samples)-1), 'display identity')
        b = bend['steps'][j]
        close([v['load_n'],v['opening_mm'],v['plastic_pct'],record['seconds']],
              [b['load_n'],b['gap_mm'],b['plastic_pct'],i*form['duration_s']/(len(samples)-1)],
              'display values')
        previous = j
    require(previous == len(bend['steps'])-1, 'incomplete unloading')
    seam = rep['seam']
    end = bend['steps'][-1]
    z = (end['xy'][-1][1] - .5*bend['config']['t']*math.cos(end['theta'][-1]))*.001
    close(seam['joint_midpoint_local_m'], [0., 0., z], 'edge midpoint')
    close(seam['outer_opening_mm'], free['residual_outer_gap_mm'], 'joint width', 1.e-5)
    close(seam['length_m'], bend['config']['width']*.001, 'axial length')
    require(seam['profile_sha256'] == fixture['profile_sha256'], 'seam uses a different profile')
    return dict(**fixture, bend_sha256=info['bend_sha256'], display_states=len(samples),
                solver_increments=free['steps'], fitted_od_mm=free['fitted_od_mm'],
                outer_gap_mm=free['residual_outer_gap_mm'], neutral_gap_mm=free['residual_gap_mm'],
                max_world_jump_mm=link['max_world_discontinuity_m']*1000.)


def check_body(row, s, held, profile):
    require(row['path'] == BODY and row['phase'] == s['phase'] and
            row['step'] == s['end']+held and row['profile'] == profile['profile_sha256']
            and row['vertices'] == profile['vertices'] and
            math.isclose(row['mass_kg'], profile['mass_kg'], rel_tol=1.e-5),
            'mass, profile, step or path mismatch at '+s['phase'])


def saddles(rails):
    return rails.reshape(-1, 2, 2).sum(axis=2)


def minimum_average(values):
    require(len(values) >= WINDOW, 'insufficient 100 ms history')
    return float(np.convolve(values, np.ones(WINDOW)/WINDOW, mode='valid').min())


def phase_table(rows, descriptor, world, held, racks):
    g, p = descriptor['group'], descriptor['phase']
    n = descriptor['end'] - descriptor['begin']
    require(len(rows) == n, f'truncated phase {g} {p}')
    for tick,row in enumerate(rows, descriptor['begin']+1):
        w = json.loads(next(world))
        require((row['group'],row['phase']) == (g,p) and abs(row['time_s']*HZ-tick)<1.e-6
                and row['wall_step'] == tick+held and w['step'] == tick and list(w['tubes']) == [PART]
                and set(row['rack_n']) == set(racks), f'row identity at {tick}')
        t = w['tubes'][PART]
        require(t['kind'] == 'active' and all(t[k] == row[k] for k in ('center_m','axis','pads_n'))
                and all(w[k] == row[k] for k in ('q_rad','receiver_rad'))
                and w['carriers'][0] == row['cradle_m']+[row['yaw_rad']], f'world mismatch at {tick}')
    def field(key, *shape, rack=None):
        a = np.asarray([r[key] if rack is None else r[key][rack] for r in rows])
        require(a.shape == (n,*shape) and a.dtype.kind in 'iuf' and np.isfinite(a).all()
                and (not key.endswith('_n') or a.min() >= 0.), f'invalid {g} {p} {key}')
        return a
    record = {key:field(key, 4) for key in
              ['source_n','cradle_n','target_n','clamp_n','infeed_n','other_cradle_n']}
    record.update({rack:field('rack_n', 4, rack=rack) for rack in racks})
    require(max(record['other_cradle_n'].max(), field('other_n').max()) <= .01,
            f'unplanned contact {g} {p}')
    record['pads_n'] = field('pads_n',2)
    record['center_m'] = field('center_m',3)
    record['tcp_m'] = field('tcp_m',3)
    record['cradle_m'] = field('cradle_m',3)
    pose = record['pose'] = field('body_pose',4,4)
    rot = pose[:,:3,:3]
    close(pose[:,:3,3], record['center_m'], 'workpiece position')
    close(rot[:,:,1], field('axis',3), 'workpiece axis')
    require(abs(pose[:,3,:]-[0.,0.,0.,1.]).max()<1.e-7 and np.linalg.det(rot).min()>.99999
            and abs(rot.swapaxes(1,2) @ rot-np.eye(3)).max()<1.e-5, 'bad rigid pose')
    if g == 'TRACE':
        record['tip'] = field('torch_tcp_m',3)
        require(all(r['locks'] == TORCH for r in rows), 'tool locks during torch motion')
    if g in ('COUPLE','RETURN'):
        names = ORDER[g].split()
        start, finish = (('RELEASE_GRIPPER','LOCK_TORCH') if g=='COUPLE'
                         else ('RELEASE_TORCH','LOCK_GRIPPER'))
        before, after = (GRIP,TORCH) if g=='COUPLE' else (TORCH,GRIP)
        expected = (before if names.index(p) < names.index(start) else
                    after if names.index(p) >= names.index(finish) else PARKED)
        require(all(r['locks']==expected for r in rows), 'tool exchange: '+p)
    if g == 'RELEASE':
        require(all(r['locks'] == GRIP for r in rows), 'tool locks after torch return')
    return record


def gate_trace(s, log, grant, prior, rows, slot):
    """Boundary evidence must be fresh, consecutive and current for the same attempt."""
    g, p, n = s['group'], s['phase'], s['end']
    rail = GATES[g,p]
    if rail == 'rack':
        rail = slot
    key = f'{PART}/1/{g}/{p}/{n}'
    held = grant['held']
    require(grant['key'] == key and grant['scheduled'] == n and type(held) is int and
            0 <= held < 480 and grant['actual'] == n+prior+held and grant['proof'] == held,
            'bad grant '+key)
    for offset in range(-30, held+1):
        e = next(log)
        state = 'READY' if offset < 0 else ('GO' if offset == held else 'HOLD')
        require((e['part'],e['cycle'],e['attempt'],e['key'],e['tick'],e['t'],e['wall']) ==
                (PART,1,1,key,n,offset,n+prior+offset) and e['policy']=='LIVE'
                and e['state']==state and e['fault']==grant['fault'] and not e['arc'],
                'wrong gate identity or state '+key)
        a = e['actual']
        if offset <= 0:
            r = rows[offset-1]
            force = r[rail] if rail.endswith('_n') else r['rack_n'][rail]
            require(a['xyz']==r['center_m'] and a['axis']==r['axis'] and a['rails']==force
                    and a['clamps']==r['clamp_n'] and a['pads']==r['pads_n'], 'gate/trace mismatch')
        if offset > held-WINDOW:
            current = [v for v in e['packets'] if v['source']=='fixture' and v['id']==key
                       and v['acq']==v['rx']==offset]
            require(len(current)==1, 'fresh evidence missing at '+key)
            v = current[0]
            angle = math.degrees(math.acos(min(1.,abs(np.dot(a['axis'],a['refaxis'])) /
                                             math.hypot(*a['axis']))))
            close([v[k] for k in ('front','rear','pad','error','tilt')],
                  [sum(a['rails'][:2]),sum(a['rails'][2:]),max(a['pads']),
                   1000*math.dist(a['xyz'],a['ref']),angle], 'invalid fresh evidence '+key, 2.e-6)
            require(min(v['front'],v['rear']) >= .01 and v['error']<=3. and v['tilt']<=1.
                    and v['pad']<=.01 and v['locked'] is True, 'invalid support at '+key)
            if g in ('COUPLE','TRACE'):
                require(a['locks']==TORCH and min(a['clamps'])==v['clamp']>=1., 'physical interlock')
            if g=='RELEASE':
                require(a['locks']==GRIP and max(a['clamps'])<=.01, 'unsafe unclamping')
        if offset==held:
            require(e['proof']==held and e['streak']>=WINDOW, 'insufficient live samples')
    return held


def motions(table, weight, slot, ref):
    plans = [
        ('LOAD','AMR to weld jig', 'CLOSE_CONTACT LIFT CLEAR_BENCH CARRY HOLD_ABOVE_JIG '
         'LOWER OPEN_RELEASE REST_ON_JIG RETRACT_OPEN', 'cradle_n','source_n'),
        ('DELIVER','Weld jig to AMR', 'PICK_CLOSE PICK_LIFT TO_AMR AMR_LOWER AMR_OPEN AMR_CLEAR',
         'source_n','cradle_n'),
        ('DELIVER','AMR to inspection', 'UNLOAD_CLOSE UNLOAD_LIFT TO_INSPECTION INSPECT_LOWER '
         'INSPECT_OPEN INSPECT_CLEAR', 'cradle_n','target_n'),
        ('SORT','Inspection to '+slot, 'CLOSE_CONTACT LIFT CLEAR_BENCH CARRY HOLD_ABOVE_JIG '
         'LOWER OPEN_RELEASE REST_ON_JIG RETRACT_OPEN', 'target_n',slot)]
    picks = []
    for group, label, names, origin, dest in plans:
        stages = [table[group, p] for p in names.split()]
        release = names.split().index(next(p for p in names.split() if p in
                                          ('OPEN_RELEASE','AMR_OPEN','INSPECT_OPEN')))
        closed, lift, lower, opened, clear = [stages[i] for i in (0,1,release-1,release,-1)]
        def moving(key):
            return np.concatenate([s[key] for s in stages[1:release]])
        start = closed['center_m'][-1]
        close_force = closed['pads_n'][-WINDOW:]
        offset = (closed['center_m'][-WINDOW:]-closed['tcp_m'][-WINDOW:]).mean(0)
        path = moving('center_m')
        slip = np.linalg.norm(path-moving('tcp_m')-offset,axis=1)
        pads = moving('pads_n')
        weaker = minimum_average(np.concatenate([close_force,pads]).min(axis=1))
        lift_m = lift['center_m'][-1,2]-start[2]
        xy = float(np.linalg.norm(path[-1,:2]-start[:2]))
        suspended = max(stage[k].max() for stage in stages[2:release-1] for k in (origin,dest))
        require(close_force.min()>=weight*.1 and pads.min()>.01 and weaker>=weight*.1 and slip.max()<=.003
                and lift_m>.08 and xy>=.049 and suspended<=.01, 'unsupported grasp '+label)
        def reference(data, name):
            return data['cradle_m'][-1] if name=='cradle_n' else ref[name]
        require(math.dist(start,reference(closed,origin)) <= .003,'wrong pickup location '+label)
        pre = lower[dest][-WINDOW:]
        seat_err = np.linalg.norm(lower['center_m'][-WINDOW:]-reference(lower,dest),axis=1)
        peak_pad = max(opened['pads_n'][-WINDOW:].max(), clear['pads_n'].max())
        end = clear['center_m'][-1]
        final_error = math.dist(end,reference(clear,dest))
        rails = clear[dest][-WINDOW:]
        require(seat_err.max()<=.003 and lower['pads_n'][-WINDOW:].min()>=weight*.1
                and saddles(pre).min()>=.01 and peak_pad<=.01 and final_error<=.003
                and saddles(rails).min()>=.01 and rails.sum(axis=1).mean()>=.8*weight,
                'unsupported release '+label)
        picks.append(dict(leg=label, lift_mm=1000*lift_m, xy_displacement_mm=1000*xy,
                          initial_center_m=start.tolist(), final_center_m=end.tolist(),
                          min_closed_pad_N=close_force.min(), min_moving_pad_N=pads.min(),
                          weakest_pad_min_100ms_mean_N=weaker, max_slip_mm=1000*slip.max(),
                          max_carry_support_N=suspended, min_preopen_saddle_N=saddles(pre).min(),
                          settled_saddles_N=saddles(rails)[-1].tolist(), released_peak_pad_N=peak_pad,
                          max_preopen_error_mm=1000*seat_err.max(), final_seat_error_mm=1000*final_error))
    return picks


def seam_evidence(table, cycle, seam):
    xyz = np.asarray(seam['joint_midpoint_local_m'])
    ends = xyz + np.array([[0.,-.2625,0.],[0.,.2625,0.]])
    def world(m):
        return ends @ m[:3,:3].T + m[:3,3]
    rolls, edges = {}, {}
    for phase, previous in [('CLAMP_CLOSE',('LOAD','RETRACT_OPEN')),
                            ('CLAMP_HOLD',('COUPLE','CLAMP_CLOSE')),
                            ('CLEAR_RACK',('COUPLE','VERIFY_TORCH'))]:
        a = cycle['alignment'][phase]
        m = np.asarray(a['pose'])
        # A held handoff has an extra time interval between nominal snapshots.
        close(m,table[previous]['pose'][-1], 'alignment: '+phase, 1.e-4)
        close(world(m),[a['start_world_m'],a['end_world_m']], 'seam edge placement')
        close(a['normal_world'],m[:3,2],'seam normal')
        rolls[phase] = math.degrees(math.atan2(m[0,2],m[2,2]))
        close(a['grip_roll_deg'],rolls[phase],'seam registration')
        edges[phase] = world(m)
    close(cycle['seam_registration'],cycle['alignment']['CLEAR_RACK']['pose'],'seam reference')
    require(cycle['welding']['seam']==seam, 'different seam at weld')
    on = table['TRACE','WELD']
    trace = cycle['weld_samples']
    arc = [v for v in trace if v['arc']]
    require(len(arc)==len(on['pose'])==20*HZ and
            all(v['arc']==(v['phase']=='WELD') and v['fixture_rad']==0. for v in trace),
            'arc clock, duration or rotation')
    for key, channel in [('body_pose','pose'),('source_n','source_n'),('clamp_n','clamp_n')]:
        close([v[key] for v in arc], on[channel], 'weld stream mismatch '+key)
    tips = np.array([r['tcp_m'] for r in arc])
    close(tips,on['tip'],'measured TCP',.0001)
    m = on['pose']
    local = np.einsum('nji,nj->ni', m[:,:3,:3], tips-m[:,:3,3])-xyz
    x,y,z = local.T
    target = np.asarray([a['target_y_m'] for a in arc])
    clock = np.arange(1,len(arc)+1)/HZ
    # Integrate the trapezoid independently. The two 0.6 s ramps lose 0.6 s
    # of full-speed motion together, and the required stroke is 525 mm.
    moving = (clock**2 - np.maximum(0.,clock-.6)**2 - np.maximum(0.,clock-19.4)**2)/1.2
    close(target, .525*(moving/19.4-.5), 'axial feed command')
    error = np.linalg.norm(local-np.column_stack([np.zeros_like(y),target,np.full_like(y,.005)]),axis=1)
    require(np.max(np.abs(x))<.001 and np.max(np.abs(z-.005))<=.001 and
            error.max()<.002 and abs(y[0]+.2625)<.001 and abs(y[-1]-.2625)<.001 and
            np.diff(y).min()>=-.00005 and np.diff(y).max()<=.001, 'arc trajectory')
    require(on['clamp_n'].min()>=1. and saddles(on['source_n']).min()>=.01
            and on['pads_n'].max()<=.01, 'clamp or support loss during arc')
    before, after = edges['CLAMP_CLOSE'],edges['CLEAR_RACK']
    drift = np.linalg.norm((ends @ m[:,:3,:3].transpose(0,2,1)+m[:,None,:3,3])-after,axis=2)
    require(drift.max()<=.001,'seam moved during welding')
    return dict(roll_deg=rolls, seam_before_clamping_m=before.tolist(), registered_seam_m=after.tolist(),
                clamp_edge_shift_mm=1000*np.linalg.norm(after-before,axis=1).max(),
                max_edge_motion_in_arc_mm=1000*drift.max(), arc_ticks=len(arc),
                min_per_clamp_N=on['clamp_n'].min(axis=0).tolist(),
                min_per_saddle_N=saddles(on['source_n']).min(axis=0).tolist(),
                stroke_mm=1000*(y[-1]-y[0]), max_lateral_mm=1000*abs(x).max(),
                gap_range_mm=[1000*z.min(),1000*z.max()], max_tracking_error_mm=1000*error.max())


def fork_transfer(t,weight):
    def all_rows(key):
        return np.concatenate([t['SUPPLY',phase][key] for phase in ORDER['SUPPLY'].split()])
    a,b = saddles(all_rows('infeed_n')),saddles(all_rows('cradle_n'))
    contact = np.flatnonzero(b.min(axis=1)>.01)
    loading = np.flatnonzero(a.max(axis=1)>.01)
    require(len(contact)>0 and len(loading)>0, 'missing fork or AMR contact')
    first, last = int(contact[0]),int(loading[-1])
    require(720 <= first <= last < 1320 and a[WINDOW:first].min()>.01 and
            b[first:].min()>.01 and all_rows('pads_n').max()<=.01 and
            minimum_average((a+b).sum(axis=1))>=.8*weight, 'fork/AMR support transition')
    return dict(first_two_saddle_contact_s=(first+1)/HZ,last_fork_load_s=(last+1)/HZ,
                shared_contact_samples=int(np.count_nonzero((a.min(axis=1)>.01)&(b.min(axis=1)>.01))),
                final_fork_N=float(a[-1].sum()),final_cradle_N=float(b[-1].sum()))


def transport(t, g, p):
    section = t[g,p]
    centers = section['center_m']
    path = float(np.linalg.norm(np.diff(section['cradle_m'][:,:2],axis=0),axis=1).sum())
    error = float(np.linalg.norm(centers-section['cradle_m'],axis=1).max())
    supports = saddles(section['cradle_n'])
    require(path>1. and error<=.005 and section['pads_n'].max()<=.01 and
            min(map(minimum_average,supports.T))>=.01, 'AMR transport '+p)
    return dict(path_m=path, max_seat_error_mm=error*1000,
                min_per_saddle_N=supports.min(axis=0).tolist())


def replay(root):
    root = Path(root)
    files = list(root.glob('formed_line_*.json'))
    require(len(files)==1,'one report required')
    path = files[0]
    report = read(path)
    require(report['status']=='PASSED_SIMULATED_FORMED_LINE' and not report['errors'] and
            report['dt_sec']==1/HZ and len(report['cycles'])==1, 'unsuccessful or incomplete run')
    if (root/'status').exists():
        require((root/'status').read_text().strip()=='0', 'nonzero simulator exit')
    profile = check_profile(root,report)
    plan = report['sequence']
    steps = nominal(plan)
    c = report['cycles'][0]
    part, slot, decision = c['part_id'], c['slot'], c['decision']
    require(part==decision['part_id']==c['scan']['part_id']==PART and
            c['attempt']==c['scan']['attempt']==1 and
            c['pipe_path']==c['welding']['pipe_path']==c['scan']['pipe_path']==BODY and
            decision['valid'] is True and decision['rack']==slot and
            decision['release_eligible']==(slot=='SHIPPING') and
            {'PASS':'SHIPPING','REWORK':'REWELD','FAIL':'REJECT'}[decision['verdict']]==slot
            and report['occupancy']=={slot:PART}, 'decision to physical rack mismatch')
    plant = read(root/'plant.json')
    checks = report['body_checks']
    require(plant==report['revalidation'] and len(plant['gates'])==len(GATES)
            and plant['policy']=='LIVE' and len(checks)==len(plan), 'incomplete admission or mass log')
    ticks = path.with_suffix('.ticks')
    require(sorted(p.name for p in ticks.glob('*.jsonl.gz')) ==
            [f'{i:04d}.jsonl.gz' for i in range(len(plan))], 'phase file inventory')
    table = {}
    held = grants = samples = 0
    gates = (json.loads(line) for line in (root/'gates.jsonl').read_bytes().splitlines())
    with gzip.open(path.with_suffix('.world.gz')) as world:
        for i, s in enumerate(plan):
            key = s['group'],s['phase']
            with gzip.open(ticks/f'{i:04d}.jsonl.gz') as stream:
                rows = [json.loads(x) for x in stream]
            table[key] = phase_table(rows,s,world,held,report['outputs'])
            if key in GATES:
                add = gate_trace(s,gates,plant['gates'][grants],held,rows,slot)
                held += add
                samples += 31+add
                grants += 1
            check_body(checks[i],s,held,profile)
        require(next(world,None) is None and next(gates,None) is None, 'trailing evidence')
    physics = report['physics']
    require(steps==plant['nominal_ticks'] and held==plant['held'] and
            steps+held==plant['physics_ticks']==physics['completed_physics_steps']
            and physics['manual_step_failed'] is False and grants==11, 'clock or admission count')
    close(physics['explicit_physics_time_sec'],(steps+held)/HZ,'dynamics clock')
    positions = np.concatenate([a['center_m'] for a in table.values()])
    peak_step = np.linalg.norm(np.diff(positions,axis=0),axis=1).max()
    require(peak_step<=1.55/HZ and math.dist(positions[0],report['shell_start_m'])<.003,
            'unexplained workpiece jump')
    refs = {'source_n':report['fixture']['jig']['center_parent_m'],
            'target_n':report['station']['seat_m'], slot:report['outputs'][slot]['center_stage_m']}
    for name, a in table.items():
        require(all(a[k].max()<=.01 for k in report['outputs'] if name[0]!='SORT' or k!=slot),
                'stray rack contact')
    weight = profile['mass_kg']*9.81
    picks = motions(table,weight,slot,refs)
    profile.update(live_mass_range_kg=[min(r['mass_kg'] for r in checks),max(r['mass_kg'] for r in checks)],
                   identity_ticks=steps, phase_end_checks=len(checks), max_center_step_mm=1000*peak_step)
    return dict(verified=True, run=path.stem, report_sha256=digest(path),
                nominal_ticks=steps, held_ticks=held, physics_ticks=steps+held, hz=HZ,
                boundary_samples=samples, boundary_grants=grants, profile=profile,
                tool_sequence=['gripper','both parked','torch','both parked','gripper'],
                fork_to_amr=fork_transfer(table,weight),
                inbound=transport(table,'SUPPLY','SUPPLY_TRANSPORT'),
                outbound=transport(table,'DELIVER','TRANSPORT'), transfers=picks,
                seam=seam_evidence(table,c,report['seam']),
                disposition=dict(verdict=decision['verdict'], slot=slot, identity=part,
                                 position_error_mm=picks[-1]['final_seat_error_mm']),
                scope='World identity at all scheduled steps, physical holds from boundary samples, '
                      'live mass and USD mesh at phase ends. Optical scores require separate replay.')


def self_test():
    """Synthetic checks exercise rejection paths only."""
    phases = [(g,p) for g,names in ORDER.items() for p in names.split()]
    plan = [dict(group=g,phase=p,begin=i*120,end=(i+1)*120,part_id=PART,attempt=1,
                 cycle=1,carrier='A') for i,(g,p) in enumerate(phases)]
    require(nominal(plan)==len(plan)*120,'fixture')
    profile = dict(profile_sha256='x',vertices=964,mass_kg=3.93785)
    row = dict(profile='x',phase=plan[0]['phase'],step=120,path=BODY,mass_kg=3.93785,vertices=964)
    check_body(row,plan[0],0,profile)
    faults = ('mass','digest','path','step','gap','wrong attempt','missing phase')
    for fault in faults:
        try:
            if fault in faults[:4]:
                bad = dict(row,**{'mass':{'mass_kg':.25},'digest':{'profile':'bad'},
                                  'path':{'path':'wrong'},'step':{'step':121}}[fault])
                check_body(bad,plan[0],0,profile)
            else:
                bad = [dict(s) for s in plan]
                if fault=='gap':
                    bad[-1]['begin']+=1
                elif fault=='wrong attempt':
                    bad[1]['attempt']=2
                else:
                    bad.pop()
                nominal(bad)
        except ValueError:
            continue
        raise ValueError('failed to reject '+fault)
    return dict(synthetic_only=True,rejected=list(faults))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if not args.self_test and args.directory is None:
        parser.error('supply --self-test or run directory')
    print(json.dumps(self_test() if args.self_test else replay(args.directory), indent=2, allow_nan=False))
