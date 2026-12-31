"""Read-only replay of the three-sheet, four-pass line. Requires only NumPy.

Run python tests/check_multi.py <directory> or python tests/check_multi.py --self-test.
The shared helpers in check_payload and audit_bend are offline checks, independent
of the controller. No scene imports, simulation, image classification or file writes.
"""
import argparse
from collections import defaultdict
import gzip
from itertools import groupby
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_bend
import check_payload as single
from check_payload import (HZ, WINDOW, require, close, read, digest, saddles, minimum_average,
                           TORCH, GRIP, PARKED, ORDER)

PARTS = ('TUBE_01', 'TUBE_02', 'TUBE_03')
# part, attempt, simulated bead omission (mm), expected decision, physical destination
PASSES = [(PARTS[0], 1, 22, 'REWORK', 'REWELD'), (PARTS[1], 1, 0, 'PASS', 'SHIPPING'),
          (PARTS[2], 1, 65, 'FAIL', 'REJECT'), (PARTS[0], 2, 0, 'PASS', 'SHIPPING2')]
FINAL = {slot: part for part, _, _, _, slot in PASSES[1:]}
GATES = {**single.GATES, ('RELOAD', 'AMR_CLEAR'): 'cradle_n', ('BACK', 'BACK_LOADED'): 'cradle_n'}
RESET = 'EMPTY_TO_SEAT WRIST_RESTORE EMPTY_TO_DOCK'
RELOAD = 'WRIST_RESTORE PICK_APPROACH PICK_CLOSE PICK_LIFT TO_AMR AMR_LOWER AMR_OPEN AMR_CLEAR'
FORM_WINDOWS = [(-3312, 0), (14520, 17832), (37020, 40332)]
CAMERA = [1, 901, 1801, 2701, 3600]


def part_key(s):
    return s['cycle'], s['group'], s['phase']


def occupied(s):
    return not (s['group'] == 'INDEX' or s['group'] == 'BACK' and s['phase'] != 'BACK_LOADED')


def key(s):
    return '/'.join(str(s[x]) for x in ('part_id', 'attempt', 'group', 'phase', 'end'))


def schedule(plan):
    """Validate the per-object sequence independently of global serialization order."""
    end = max(s['end'] for s in plan)
    require(end == 140088 and len({part_key(s) for s in plan}) == len(plan), 'clock or repeated segment')
    phases = {part_key(s): s for s in plan}
    by_part = defaultdict(list)
    owners = np.zeros(end+1, dtype=int)
    previous = 0
    for s in plan:
        n, group, phase = part_key(s)
        start, stop = s['begin'], s['end']
        require(type(n) is int and 1 <= n <= 4 and type(start) is type(stop) is int
                and previous <= start < stop <= end and type(s['attempt']) is int
                and (s['part_id'], s['attempt']) == PASSES[n-1][:2], 'wrong segment identity or time')
        previous = start
        carrier = None
        if group in ('SUPPLY', 'LOAD', 'DELIVER', 'BACK', 'RELOAD'):
            carrier = 'B' if (group in ('SUPPLY', 'LOAD') and n in (2, 3)
                              or phase in ('BACK_STOCK', 'ENTER_STOCK')) else 'A'
        require(s['carrier'] == carrier, 'wrong assigned carrier '+key(s))
        if occupied(s):
            by_part[n].append(s)
            owners[start+1:stop+1] += 1
    require(owners[1:].min() >= 1, 'unexplained idle interval')
    empty = {(2, 'BACK', 'ENTER_STOCK'), (2, 'BACK', 'BACK_STOCK'), (3, 'BACK', 'BACK_STOCK'),
             (1, 'BACK', 'BACK_EMPTY'), (2, 'BACK', 'BACK_EMPTY'), (2, 'INDEX', 'INDEX_BANK'),
             (3, 'INDEX', 'INDEX_BANK')}
    require({part_key(s) for s in plan if not occupied(s)} == empty, 'empty moves')
    for n in range(1, 5):
        expected = {g: p for g, p in ORDER.items() if g != 'SUPPLY' or n < 4}
        if n in (1, 2):
            expected['RESET'] = RESET
        if n == 1:
            expected.update(RESET=RESET+' SEEK_REWELD', RELOAD=RELOAD, BACK='BACK_LOADED')
        seq = by_part[n]
        require([(s['group'], s['phase']) for s in seq] ==
                [(g, p) for g, names in expected.items() for p in names.split()], f'cycle {n} order')
        for a, b in zip(seq, seq[1:]):
            if b['phase'] == 'SEEK_REWELD':
                require(a['end'] < b['begin'] == phases[3, 'SORT', 'RETRACT_OPEN']['end'],
                        'rework retrieval order')
            else:
                require(a['end'] == b['begin'], 'phase gap or overlap before '+key(b))
        if n < 4:
            require(seq[0]['begin'] >= FORM_WINDOWS[n-1][1], 'supply before sheet handoff')
            if n > 1:
                require(phases[n, 'INDEX', 'INDEX_BANK']['end'] <= FORM_WINDOWS[n-1][0],
                        'forming before indexing')
    require(by_part[1][-1]['end'] == by_part[4][0]['begin'], 'return and repair disconnected')
    return phases, end, owners


def formation(root, rep):
    """Recover shell vertices, mass, inertia, seam and handoff from the bend record."""
    path = root/'bend.json'
    bend = read(path)
    free, sha = audit_bend.verify(bend), digest(path)
    form = read(root/'forming.json')
    require(form == rep['forming'] and form['body_paths'] == ['/World/'+p for p in PARTS]
            and len(form['runs']) == len(rep['fixtures']) ==
            len(rep['feeders']) == 3, 'incomplete forming evidence')
    cfg, end, seam = bend['config'], bend['steps'][-1], rep['seam']
    z = (end['xy'][-1][1] - .5*cfg['t']*math.cos(end['theta'][-1]))*.001
    close(seam['joint_midpoint_local_m'], [0., 0., z], 'seam midpoint')
    close(seam['outer_opening_mm'], free['residual_outer_gap_mm'], 'outer gap', 1.e-5)
    close(seam['length_m'], cfg['width']*.001, 'seam length')
    start = rep['shell_start_m']
    profiles = {}
    for i, part in enumerate(PARTS):
        run, f, feed = form['runs'][i], rep['fixtures'][i], rep['feeders'][i]
        body = '/World/'+part
        info = run['info']
        link = info['continuity']
        require(run['part_id'] == part and (run['begin'], run['end']) == FORM_WINDOWS[i]
                and run['duration_s'] == (run['end']-run['begin'])/HZ
                and run['body_paths'] == info['parts'] == [body]
                and feed['block_path'] == f['block_path'] == body
                and f['pipe_attachment'] is False and f['pipe_pose_writes_during_test'] is False
                and info['physics_pose_writes'] == 0 and info['bend_sha256'] == sha
                and info.get('initial_transforms_written', 0) == int(i>0)
                and info['display_clock_only'] is (i == 0)
                and link['released_profile'] is True and link['max_point_discontinuity_m'] == 0
                and 0 <= link['max_world_discontinuity_m'] <= 1.e-6, 'bad handoff '+part)
        # All three forks move under the same roll former. The registration
        # reference is the first dock, not the other forks' cold-start locations.
        fixture = audit_bend.verify_link(bend, dict(fixture=f, feeder=rep['feeders'][0],
                                         mass_kg=rep['mass_kg'], shell_start_m=start))
        require(seam['profile_sha256'] == fixture['profile_sha256'] == link['sha256'] ==
                info['profile_sha256'] and link['vertices'] == fixture['vertices'] == 964,
                'different shell '+part)
        close(link['start_center_m'], start, 'handoff location '+part)
        close(info['mass_kg'], free['mass_kg'], 'formed mass '+part)
        samples = run['samples']
        require(len(samples) == 221 and [k for k, _ in groupby(samples, lambda s:s['sample']['phase'])] ==
                'SHEET BEND UNLOAD EXTRACT LOWER_TO_FORK HANDOFF'.split(), 'display stages '+part)
        j = -1
        for frame, row in enumerate(samples):
            s = row['sample']
            clock = frame * run['duration_s']/220
            require(row['frame'] == frame and j <= s['bend_index'] < len(bend['steps'])
                    and (not i or row['tick'] == run['begin']+round(frame*(run['end']-run['begin'])/220))
                    and s['handoff'] == (frame == 220), 'forming clock '+part)
            j = s['bend_index']
            b = bend['steps'][j]
            close([row['seconds'], s['time_s'], s['load_n'], s['opening_mm'], s['plastic_pct']],
                  [clock, clock, b['load_n'], b['gap_mm'], b['plastic_pct']], 'bend display '+part)
        require(j == len(bend['steps'])-1, 'missing springback')
        profiles[part] = dict(**fixture, display_samples=len(samples), handoff_tick=run['end'],
                              world_jump_mm=1000*link['max_world_discontinuity_m'])
    return dict(bend_sha256=sha, shared_solver_increments=free['steps'], fitted_od_mm=free['fitted_od_mm'],
                outer_gap_mm=free['residual_outer_gap_mm'], parts=profiles)


def check_body(row, s, wall, profile):
    require(part_key(row) == part_key(s) and row['step'] == wall
            and row['path'] == '/World/'+s['part_id'] and row['profile'] == profile['profile_sha256']
            and row['vertices'] == profile['vertices'] == 964
            and math.isclose(row['mass_kg'], profile['mass_kg'], rel_tol=1.e-5),
            'phase-end body identity, mass or geometry '+key(s))


def authorize(rep, phases):
    """Validate that each actual destination matches that attempt's disposition."""
    require(len(rep['cycles']) == 4 and rep['occupancy'] == FINAL
            and rep['synthetic_gaps_mm'] == dict(zip(PARTS, (22, 0, 65))), 'wrong batch recipe')
    for n, (part, attempt, gap, verdict, slot) in enumerate(PASSES, 1):
        c = rep['cycles'][n-1]
        d, scan, w = c['decision'], c['scan'], c['welding']
        require(all((x['part_id'], x['attempt'], x['pipe_path']) == (part, attempt, '/World/'+part)
                    for x in (c, d, scan, *scan['observations'])) and
                w['pipe_path'] == c['pipe_path'] and w['synthetic_gap_mm'] == gap
                and w['retained_original_bead'] is (n == 4)
                and scan['valid'] is d['valid'] is True and d['verdict'] == verdict and c['slot'] == slot
                and d['rack'] == ('SHIPPING' if verdict == 'PASS' else slot)
                and d['release_eligible'] is (verdict == 'PASS')
                and [e['tick'] for e in scan['observations']] == scan['sample_ticks'] == CAMERA
                and c['scan_step'] == phases[n, 'VISION', 'RGB_SCAN']['end'], f'wrong cycle {n} destination')
        # A separate check catches use of a legacy light-load guard even
        # when actual motion would happen to pass the new force criterion.
        audit = ['loading', 'delivery', 'sorting']
        if n == 1:
            audit.append('rework_pickup')
        mass = rep['mass_kg']
        for name in audit:
            ctrl = c[name]
            close([ctrl[k] for k in ('mass_kg', 'minimum_bilateral_force_n',
                                     'minimum_rest_force_n', 'force_window_sec')],
                  [mass, .1*mass*9.81, .8*mass*9.81, WINDOW/HZ], f'wrong {name} limits in cycle {n}')
    reload = rep['cycles'][0]['rework_pickup']
    require(reload['source_rack'] == 'REWELD' and reload['destination'] == 'AMR'
            and not reload['errors'], 'missing rework collection')


def clocks(root, rep, phases, steps, owners):
    plant = read(root/'plant.json')
    require(plant == rep['revalidation'] and plant['policy'] == 'LIVE', 'controller mismatch')
    expected = sorted((s for s in phases.values() if part_key(s)[1:] in GATES), key=lambda s:s['end'])
    grants = plant['gates']
    require(len(grants) == len(expected) == 45, 'need 45 grants')
    additions = np.zeros(steps+1, dtype=int)
    prior = 0
    by_id = {}
    for s, g in zip(expected, grants):
        n, t, held = s['cycle'], s['end'], g['held']
        require(key(s) == g['key'] and g['scheduled'] == t and type(held) is int and 0 <= held < 480
                and g['proof'] == held and g['actual'] == t+prior+held
                and (held == 0 or owners[t] == 1), 'invalid grant '+key(s))
        if s['group'] == 'VISION':
            require(rep['cycles'][n-1]['scan_physics_step'] == t+prior, 'inspection clock')
        additions[t] += held
        by_id[key(s)] = dict(grant=g, log=[], prior=prior)
        prior += held
    physics = rep['physics']
    require(steps == plant['nominal_ticks'] and prior == plant['held']
            and steps+prior == plant['physics_ticks'] == physics['completed_physics_steps']
            and physics['manual_step_failed'] is False, 'inconsistent physics clocks')
    close(physics['explicit_physics_time_sec'], (steps+prior)/HZ, 'physics duration')
    close(plant['total_s'], (steps+prior-FORM_WINDOWS[0][0])/HZ, 'double counted forming intervals')
    for line in (root/'gates.jsonl').read_bytes().splitlines():
        event = json.loads(line)
        by_id[event['key']]['log'].append(event)
    after = np.arange(steps+1)+np.cumsum(additions)
    return by_id, after-additions, after


def gate_trace(s, boundary, rows, refs, slot):
    """Verify consecutive live observations and physical truth before each GO."""
    g, p = s['group'], s['phase']
    rail = GATES[g,p]
    grant, log = boundary['grant'], boundary['log']
    held, ident = grant['held'], key(s)
    require(len(log) == 31+held, 'gate log length '+ident)
    for offset, event in enumerate(log, -30):
        state = 'READY' if offset < 0 else 'GO' if offset == held else 'HOLD'
        require((event['part'], event['attempt'], event['cycle'], event['group'], event['phase']) ==
                (s['part_id'], s['attempt'], s['cycle'], g, p) and event['tick'] == s['end']
                and event['t'] == offset and event['wall'] == s['end']+boundary['prior']+offset
                and event['state'] == state and event['policy'] == 'LIVE'
                and event['fault'] == grant['fault'] and not event['arc'], 'wrong event '+ident)
        a = event['actual']
        r = rows[min(0, offset)-1]
        if offset <= 0:
            force = r['rack_n'][slot] if rail == 'rack' else r[rail]
            require(a['xyz'] == r['center_m'] and a['axis'] == r['axis'] and a['rails'] == force
                    and a['pads'] == r['pads_n'] and a['clamps'] == r['clamp_n']
                    and event['q'] == r['q_rad'] and event['q2'] == r['receiver_rad'],
                    'gate does not match raw observations '+ident)
        else:
            for arm, cmd in [('q','cmd'), ('q2','cmd2')]:
                require(event[cmd] == log[30][cmd] and
                        max(abs(a-b) for a,b in zip(event[arm], event[cmd])) < .03, 'arm moved in hold')
        if offset <= held-WINDOW:
            continue
        live = [v for v in event['packets'] if v['id'] == ident and v['source'] == 'fixture'
                and v['acq'] == v['rx'] == offset]
        require(len(live) == 1, 'insufficient fresh evidence '+ident)
        v = live[0]
        ref = r['cradle_m'] if rail == 'cradle_n' else refs[slot if rail == 'rack' else rail]
        direction = ([-math.sin(r['yaw_rad']), math.cos(r['yaw_rad']), 0.] if rail == 'cradle_n'
                     else [0.,1.,0.] if rail == 'source_n' else [1.,0.,0.])
        close(a['ref'], ref, 'gate seat', 1.e-5)
        close(a['refaxis'], direction, 'gate axis', 1.e-5)
        tilt = math.degrees(math.acos(min(1., abs(np.dot(a['axis'], a['refaxis']))/math.hypot(*a['axis']))))
        close([v[k] for k in ('front', 'rear', 'error', 'tilt', 'pad')],
              [sum(a['rails'][:2]), sum(a['rails'][2:]), 1000*math.dist(a['xyz'], a['ref']),
               tilt, max(a['pads'])], 'false physical evidence '+ident, 2.e-6)
        require(min(v['front'], v['rear']) >= .01 and v['error'] <= 3 and v['tilt'] <= 1
                and v['pad'] <= .01 and v['locked'] is True, 'support loss '+ident)
        if g in ('COUPLE', 'TRACE'):
            require(min(a['clamps']) == v['clamp'] >= 1. and a['locks'] == TORCH
                    and math.dist(a['gripper_xyz_m'], a['xyz']) >= .095, 'torch interlock')
        if g == 'RELEASE':
            require(a['locks'] == GRIP and max(a['clamps']) <= .01, 'release interlock')
    require(log[-1]['proof'] == held and log[-1]['streak'] >= WINDOW, 'incomplete live samples')


def phase_table(s, rows, refs):
    n, group, phase = part_key(s)
    size = s['end']-s['begin']
    require(len(rows) == size, 'truncated phase '+key(s))
    slot = PASSES[n-1][4]

    def field(name, *shape, rack=None):
        x = np.asarray([r[name] if rack is None else r[name][rack] for r in rows])
        require(x.shape == (size, *shape) and x.dtype.kind in 'iuf' and np.isfinite(x).all()
                and (not name.endswith('_n') or x.min() >= 0), 'bad '+name+' '+key(s))
        return x

    a = {name: field(name, 4) for name in
         ('source_n', 'cradle_n', 'target_n', 'infeed_n', 'clamp_n', 'other_cradle_n')}
    a.update({rack:field('rack_n', 4, rack=rack) for rack in refs if not rack.endswith('_n')})
    a.update(pads_n=field('pads_n', 2), center_m=field('center_m', 3), tcp_m=field('tcp_m', 3),
             cradle_m=field('cradle_m', 3), pose=field('body_pose', 4, 4))
    m = a['pose']
    rot = m[:,:3,:3]
    close(m[:,:3,3], a['center_m'], 'workpiece center')
    close(rot[:,:,1], field('axis', 3), 'workpiece direction')
    require(np.linalg.det(rot).min() > .99999 and abs(rot.swapaxes(1,2) @ rot-np.eye(3)).max() < 1.e-5
            and abs(m[:,3,:]-[0.,0.,0.,1.]).max() < 1.e-7, 'nonrigid pose '+key(s))
    allowed = {'SUPPLY': ['infeed_n','cradle_n'], 'LOAD': ['source_n','cradle_n'],
               'COUPLE': ['source_n','clamp_n'], 'TRACE': ['source_n','clamp_n'],
               'RETURN': ['source_n','clamp_n'], 'RELEASE': ['source_n','clamp_n'],
               'DELIVER': ['source_n','cradle_n','target_n'], 'CLEAR': ['target_n'],
               'VISION': ['target_n'], 'SORT': ['target_n',slot], 'RESET': [slot],
               'RELOAD': [slot,'cradle_n'], 'BACK': ['cradle_n']}[group]
    support = {*refs, 'cradle_n', 'clamp_n', 'other_cradle_n', 'infeed_n'}
    require(field('other_n').max() <= .01 and all(a[k].max() <= .01 for k in support.difference(allowed)),
            'unexpected contact '+key(s))
    if group in ('RESET', 'CLEAR', 'VISION'):
        seat = slot if group == 'RESET' else 'target_n'
        require(saddles(a[seat]).min() >= .01 and a['pads_n'].max() <= .01
                and np.linalg.norm(a['center_m']-refs[seat],axis=1).max() <= .003, 'idle support '+key(s))
    if group == 'TRACE':
        a['tip'] = field('torch_tcp_m', 3)
    if group in ('COUPLE','RETURN','TRACE','RELEASE'):
        expected = TORCH if group == 'TRACE' else GRIP
        if group in ('COUPLE', 'RETURN'):
            phases = ORDER[group].split()
            start, stop, before, after = (('RELEASE_GRIPPER', 'LOCK_TORCH', GRIP, TORCH)
                                          if group == 'COUPLE' else
                                          ('RELEASE_TORCH', 'LOCK_GRIPPER', TORCH, GRIP))
            expected = (before if phases.index(phase) < phases.index(start) else
                        after if phases.index(phase) >= phases.index(stop) else PARKED)
        require(all(r['locks'] == expected for r in rows) and a['pads_n'].max() <= .01,
                'unexpected tool state '+key(s))
    if phase in ('TRANSPORT', 'SUPPLY_TRANSPORT', 'BACK_LOADED'):
        yaw = field('yaw_rad')
        axis = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=1)
        require(np.linalg.norm(rot[:,:,1]-axis,axis=1).max() < math.radians(2), 'AMR yaw '+key(s))
    return a


def standby(t, seat, slot, settling):
    force, pads, axis = t['support_n'], t['pads_n'], t['axis']
    err = math.dist(t['center_m'], seat)
    require(t['kind'] == ('parked' if slot else 'waiting') and t['slot'] == slot and err <= .003
            and len(force) == 4 and len(pads) == 2 and all(0 <= x < math.inf for x in force+pads)
            and max(pads) <= .01 and (settling or min(sum(force[:2]),sum(force[2:])) >= .01)
            and abs(math.hypot(*axis)-1) <= .001 and
            (abs(axis[0]) > math.cos(math.radians(2)) if slot else
             math.dist(axis,[0.,1.,0.]) < math.radians(2)), 'wrong standby position or support')
    return err


def streams(path, rep, profiles, phases, steps, grants, before, after, refs):
    """Join world and per-operation evidence on the same nominal tick and part."""
    plan = rep['sequence']
    ticks = path.with_suffix('.ticks')
    starts = defaultdict(list)
    expected = set()
    for i, s in enumerate(plan):
        if occupied(s):
            name = f'{i:04d}.jsonl.gz'
            starts[s['begin']+1].append((s, ticks/name))
            expected.add(name)
    require({p.name for p in ticks.glob('*.jsonl.gz')} == expected, 'phase file list')
    checks = {part_key(row):row for row in rep['body_checks']}
    require(len(checks) == len(rep['body_checks']) == len(expected), 'body evidence count')
    frames = {r['tick']:dict(part_id=run['part_id'], frame=r['frame'], phase=r['sample']['phase'])
              for run in rep['forming']['runs'][1:] for r in run['samples']}
    active, parked, tables = {}, {}, defaultdict(dict)
    peak = defaultdict(float)
    start_error = {}
    waiting, resting, masses = defaultdict(int), defaultdict(int), defaultdict(list)
    centers, last, released = {}, {}, {}
    docks = np.empty((steps, 2, 4))
    bank = np.empty((steps, 3, 3))
    coverage = 0
    try:
        with gzip.open(path.with_suffix('.world.gz')) as world:
            for tick in range(1, steps+1):
                line = next(world, None)
                require(line is not None, f'missing world tick {tick}')
                w = json.loads(line)
                require(w['step'] == tick and set(w['tubes']) == set(PARTS)
                        and w.get('forming') == frames.get(tick), f'world clock {tick}')
                docks[tick-1], bank[tick-1] = w['carriers'], w['forks_m']
                for s, file in starts[tick]:
                    part = s['part_id']
                    require(part not in active, 'concurrent manipulation of '+part)
                    active[part] = (s, gzip.open(file), [])
                for i, part in enumerate(PARTS):
                    t = w['tubes'][part]
                    handed = profiles[part]['handoff_tick']
                    if tick <= handed:
                        require(part not in active and t['kind'] == 'pending' and
                                'center_m' not in t and 'axis' not in t, 'premature activation '+part)
                        continue
                    pos = t['center_m']
                    if part not in centers:
                        err = math.dist(pos,rep['shell_start_m'])
                        require(tick == handed+1 and err < .003, 'first physics observation '+part)
                        start_error[part] = err
                    else:
                        step = math.dist(pos, centers[part])
                        require(step <= 1.55/HZ, f'unexplained workpiece jump {tick} {part}')
                        peak[part] = max(peak[part], step)
                    centers[part] = pos
                    if part not in active:
                        slot = parked.get(part)
                        require(slot or tick <= phases[i+1, 'SUPPLY', 'INFEED_SETTLE']['begin'],
                                'unassigned active part '+part)
                        standby(t, refs[slot] if slot else w['forks_m'][i], slot, tick <= handed+WINDOW)
                        if slot:
                            resting[part] += 1
                        else:
                            waiting[part] += 1
                        last[part] = t['support_n']
                        continue
                    s, f, rows = active[part]
                    n, g, p = part_key(s)
                    raw = next(f, None)
                    require(raw is not None, f'missing active row {part} {tick}')
                    r = json.loads(raw)
                    rows.append(r)
                    coverage += 1
                    require((r['group'],r['phase']) == (g,p) and abs(r['time_s']*HZ-tick) < 1.e-6
                            and r['wall_step'] == before[tick] and t['kind'] == 'active'
                            and t['slot'] is None and t['support_n'] == []
                            and all(t[x] == r[x] for x in ('center_m','axis','pads_n'))
                            and all(w[x] == r[x] for x in ('q_rad','receiver_rad'))
                            and w['carriers'][int(s['carrier']=='B')] == r['cradle_m']+[r['yaw_rad']]
                            and set(r['rack_n']) == set(rep['outputs'])
                            and (g != 'SUPPLY' or r['infeed_m'] == w['forks_m'][i]),
                            f'world or phase mismatch {part} {tick}')
                    if tick != s['end']:
                        continue
                    require(next(f, None) is None, 'extra phase samples '+key(s))
                    f.close()
                    del active[part]
                    slot = PASSES[n-1][4]
                    tables[n][g,p] = phase_table(s, rows, refs)
                    live = checks[n,g,p]
                    check_body(live, s, after[tick], profiles[part])
                    masses[part].append(live['mass_kg'])
                    if (g,p) in GATES:
                        gate_trace(s, grants[key(s)], rows, refs, slot)
                    if (g,p) == ('SORT','RETRACT_OPEN'):
                        require(part not in parked and slot not in parked.values(), 'occupied destination')
                        parked[part] = slot
                        last[part] = r['rack_n'][slot]
                        released[slot] = tick
                    if (g,p) == ('RELOAD','AMR_CLEAR'):
                        require(parked.pop(part) == 'REWELD', 'rework source was empty')
            require(next(world, None) is None and not active, 'extra or incomplete world evidence')
    finally:
        for _, f, _ in active.values():
            f.close()
    require({v:k for k,v in parked.items()} == FINAL, 'terminal occupancy mismatch')
    require(np.isfinite(bank).all() and np.isfinite(docks).all(), 'invalid fleet sample')
    for i, part in enumerate(PARTS):
        profile = profiles[part]
        profile.update(phase_end_checks=len(masses[part]), live_mass_range_kg=[min(masses[part]),max(masses[part])],
                       identity_ticks=steps-profile['handoff_tick'], first_step_error_mm=start_error[part]*1000,
                       max_center_step_mm=peak[part]*1000, standby_ticks=waiting[part], parked_ticks=resting[part])
        first = profile['handoff_tick']
        close(bank[first,i], rep['feeders'][0]['initial_fork_m'], 'fork at handoff '+part, .001)
        if i > 0:
            move = phases[i+1, 'INDEX', 'INDEX_BANK']
            require(math.dist(bank[move['begin']-1,i],bank[move['end']-1,i]) > .5, 'no empty fork indexing')
            a, b = FORM_WINDOWS[i]
            require(np.linalg.norm(bank[a-1:b,i]-rep['feeders'][0]['initial_fork_m'],axis=1).max()
                    <= 1.e-5, 'fork moved under the forming station')
    distances = np.linalg.norm(docks[:,0,:2]-docks[:,1,:2], axis=1)
    require(distances.min() >= rep['fleet']['min_center_distance_required_m'], 'fleet clearance')
    close(rep['fleet']['min_center_distance_m'], distances.min(), 'carrier separation', .001)
    outputs = {}
    for slot, part in FINAL.items():
        force = last[part]
        err = math.dist(centers[part], refs[slot])
        require(err <= .003 and min(sum(force[:2]), sum(force[2:])) >= .01, 'rack unseated '+slot)
        outputs[slot] = dict(part=part, placed_tick=released[slot], center_m=centers[part],
                             final_error_mm=err*1000, saddle_N=[sum(force[:2]),sum(force[2:])])
    return tables, dict(active_rows=coverage, identities=sum(p['identity_ticks'] for p in profiles.values()),
                        phase_end_checks=len(checks), min_amr_separation_m=distances.min(),
                        final_racks=outputs, reweld_placed_tick=released['REWELD'])


def fork_transfer(t, weight):
    """During shared contact, either fork or AMR may momentarily bear each end.

    Both ends must remain supported. After the last fork load the AMR alone
    must support the shell. Check the entire trajectory, including staging.
    """
    def rows(k):
        return np.concatenate([t['SUPPLY',p][k] for p in ORDER['SUPPLY'].split()])
    a, b = saddles(rows('infeed_n')), saddles(rows('cradle_n'))
    amr, fork = np.flatnonzero(b.min(axis=1) > .01), np.flatnonzero(a.max(axis=1) > .01)
    require(len(fork) and len(amr), 'no physical fork exchange')
    first, last = int(amr[0]), int(fork[-1])
    shared = (a.min(axis=1) > .01) & (b.min(axis=1) > .01)
    low = minimum_average((a+b).sum(axis=1))
    require(720 <= first <= last < 1320 and shared.any() and a[WINDOW:first].min() > .01
            and (a+b)[WINDOW:].min() > .01 and b[last+1:].min() > .01
            and rows('pads_n').max() <= .01 and low >= .8*weight, 'unsupported fork exchange')
    return dict(first_two_saddle_contact_s=(first+1)/HZ, last_fork_load_s=(last+1)/HZ,
                shared_contact_samples=int(shared.sum()), final_fork_N=a[-1].sum(),
                min_combined_100ms_N=low, min_amr_saddle_after_handoff_N=b[last+1:].min(),
                transient_amr_partial_samples_while_on_fork=int((b[first:last+1].min(axis=1)<=.01).sum()))


def reload_transfer(t, weight, seat):
    """Check the extra physical pickup between first and second welding attempts."""
    def get(phase):
        return t['RELOAD', phase]
    approach, closed, lift, carry, lower, opened, clear = map(get, RELOAD.split()[1:])
    def moving(k):
        return np.concatenate([stage[k] for stage in (lift, carry, lower)])
    start = closed['center_m'][-1]
    path = moving('center_m')
    bias = (closed['center_m'][-WINDOW:] - closed['tcp_m'][-WINDOW:]).mean(axis=0)
    slip = np.linalg.norm(path-moving('tcp_m')-bias,axis=1)
    rise = lift['center_m'][-1,2]-start[2]
    travel = np.linalg.norm(path[-1,:2]-start[:2])
    initial = closed['pads_n'][-WINDOW:]
    pads = moving('pads_n')
    weak = minimum_average(np.concatenate((initial, pads)).min(axis=1))
    foreign = max(carry['REWELD'].max(), carry['cradle_n'].max())
    require(math.dist(start,seat) <= .003 and initial.min() >= .1*weight and pads.min() > .01
            and saddles(approach['REWELD'][-WINDOW:]).min() > .01 and weak >= .1*weight
            and slip.max() <= .003 and rise > .08 and travel >= .049 and foreign <= .01,
            'rework pickup or suspension')
    first = saddles(lower['cradle_n'][-WINDOW:])
    last = saddles(clear['cradle_n'][-WINDOW:])
    release = max(opened['pads_n'][-WINDOW:].max(), clear['pads_n'].max())
    err = math.dist(clear['center_m'][-1], clear['cradle_m'][-1])
    prior = np.linalg.norm((lower['center_m']-lower['cradle_m'])[-WINDOW:], axis=1).max()
    require(first.min() > .01 and last.min() > .01 and last.sum(axis=1).mean() >= .8*weight
            and release <= .01 and err <= .003 and prior <= .003
            and lower['pads_n'][-WINDOW:].min() >= .1*weight, 'unseated rework release')
    return dict(leg='REWELD to AMR', lift_mm=1000*rise, xy_displacement_mm=1000*travel,
                min_closed_pad_N=initial.min(), min_moving_pad_N=pads.min(),
                weakest_pad_min_100ms_mean_N=weak, max_slip_mm=1000*slip.max(),
                max_carry_support_N=foreign, min_preopen_saddle_N=first.min(),
                settled_saddles_N=last[-1].tolist(), released_peak_pad_N=release,
                max_preopen_error_mm=1000*prior, final_seat_error_mm=1000*err)


def overlap(phases, tables, form):
    """Count concurrent nominal tasks separately from actual rolling and AMR motion."""
    scan = phases[1,'VISION','RGB_SCAN']
    weld = phases[2,'TRACE','WELD']
    incoming = phases[3,'SUPPLY','SUPPLY_TRANSPORT']
    start = max(scan['begin'], weld['begin'], form['begin'])
    end = min(scan['end'], weld['end'], form['end'])
    require(end > start, 'no simultaneous forming, welding and inspection')
    ticks = [scan['begin']+t for t in CAMERA if start < scan['begin']+t <= end]
    bend_ticks = [row['tick'] for row in form['samples']
                  if row['sample']['phase'] == 'BEND']
    timed = [t for t in ticks if min(bend_ticks) <= t <= max(bend_ticks)]
    require(timed, 'no camera observation during bending and welding')
    # Subtract the two cradles' *measured* XY positions independently. Count
    # translation over 1 micrometre per tick, excluding steering and dwell.
    concurrent = []
    for i in (1, 2):
        def movement(n, g, p):
            a = tables[n][g,p]
            desc = phases[n,g,p]
            d = np.linalg.norm(np.diff(a['cradle_m'][:,:2], axis=0),axis=1)
            return desc, d
        a, da = movement(i, 'DELIVER', 'TRANSPORT')
        b, db = movement(i+1, 'SUPPLY', 'SUPPLY_TRANSPORT')
        begin, finish = max(a['begin'],b['begin']), min(a['end'],b['end'])
        require(finish > begin+1, 'no concurrent loaded carriers')
        x = da[begin-a['begin']:finish-a['begin']-1]
        y = db[begin-b['begin']:finish-b['begin']-1]
        both = (x > 1.e-6) & (y > 1.e-6)
        concurrent.append(dict(outgoing=PARTS[i-1], incoming=PARTS[i], phase_overlap_s=(finish-begin)/HZ,
                               simultaneous_xy_ticks=int(both.sum()), simultaneous_xy_s=float(both.sum()/HZ),
                               outbound_xy_m=x[both].sum(), inbound_xy_m=y[both].sum()))
    require(any(x['simultaneous_xy_ticks'] for x in concurrent), 'no simultaneous AMR translation')
    return dict(inspection_1_weld_2_forming_3=dict(first_tick=start+1, last_tick=end,
                nominal_s=(end-start)/HZ, rgb_observations=ticks, rgb_during_bend=timed,
                bend_display_samples=sum(start<t<=end for t in bend_ticks)),
                inspection_1_weld_2_loaded_amr_3_s=max(0, min(scan['end'],weld['end'],incoming['end'])
                                                    -max(scan['begin'],weld['begin'],incoming['begin']))/HZ,
                loaded_amrs=concurrent)


def replay(root):
    root = Path(root)
    files = list(root.glob('formed_line_*.json'))
    require(len(files) == 1, 'expected one formed_line report')
    path = files[0]
    rep = read(path)
    require(rep['status'] == 'PASSED_SIMULATED_FORMED_PARALLEL' and not rep['errors']
            and rep['dt_sec'] == 1/HZ, 'run did not complete successfully')
    if (root/'status').exists():
        require((root/'status').read_text().strip() == '0', 'nonzero simulator exit')
    phases, steps, owners = schedule(rep['sequence'])
    authorize(rep, phases)
    grants, before, after = clocks(root, rep, phases, steps, owners)
    form = formation(root, rep)
    refs = {k:v['center_stage_m'] for k,v in rep['outputs'].items()}
    refs.update(source_n=rep['fixtures'][0]['jig']['center_parent_m'], target_n=rep['station']['seat_m'])
    tables, physical = streams(path, rep, form['parts'], phases, steps, grants, before, after, refs)
    runs, transfers = [], []
    for n, (part, attempt, gap, verdict, slot) in enumerate(PASSES,1):
        t = tables[n]
        c = rep['cycles'][n-1]
        weight = form['parts'][part]['mass_kg']*9.81
        picks = single.motions(t, weight, slot, refs)
        result = dict(cycle=n, part=part, attempt=attempt, simulated_gap_mm=gap, verdict=verdict,
                      slot=slot, transfers=picks, outbound=single.transport(t,'DELIVER','TRANSPORT'),
                      seam=single.seam_evidence(t, c, rep['seam']))
        if n < 4:
            result.update(fork_to_amr=fork_transfer(t, weight),
                          inbound=single.transport(t,'SUPPLY','SUPPLY_TRANSPORT'))
        if n == 1:
            picks.append(reload_transfer(t, weight, refs['REWELD']))
            result['loaded_return'] = single.transport(t,'BACK','BACK_LOADED')
        transfers.extend(picks)
        runs.append(result)
    require(len(transfers) == 17, 'missing transfer')
    rework = dict(tube='TUBE_01', rack_tick=physical['reweld_placed_tick'],
                  reload_tick=phases[1,'RELOAD','AMR_CLEAR']['end'],
                  repair_tick=phases[4,'LOAD','APPROACH_OPEN']['begin']+1,
                  rack='SHIPPING2', retained_previous_bead=True)
    metrics = dict(grasp_release_pairs=len(transfers), min_lift_mm=min(p['lift_mm'] for p in transfers),
                   max_slip_mm=max(p['max_slip_mm'] for p in transfers),
                   max_release_error_mm=max(p['final_seat_error_mm'] for p in transfers),
                   weakest_pad_min_100ms_mean_N=min(p['weakest_pad_min_100ms_mean_N'] for p in transfers),
                   weld_passes=len(runs), arc_ticks=sum(c['seam']['arc_ticks'] for c in runs),
                   min_clamp_N=min(min(c['seam']['min_per_clamp_N']) for c in runs),
                   max_tracking_error_mm=max(c['seam']['max_tracking_error_mm'] for c in runs))
    return dict(verified=True, run=path.stem, report_sha256=digest(path), hz=HZ,
                nominal_ticks=steps, physics_ticks=int(after[-1]), held_ticks=int(after[-1]-steps),
                total_seconds_including_first_forming=rep['revalidation']['total_s'],
                boundary_grants=len(grants), boundary_samples=sum(len(b['log']) for b in grants.values()),
                holds=[b['grant'] for b in grants.values() if b['grant']['held']],
                forming=form, world=physical, rework=rework, metrics=metrics,
                overlap=overlap(phases, tables, rep['forming']['runs'][2]), cycles=runs,
                scope='Offline nominal world replay after each activation. Separate physical hold samples '
                      'at gates. Mass and vertex hashes at active phase ends. One shared bend solution. '
                      'AMR drives prescribed. Optical measurements require separate validation.')


def self_test():
    """Synthetic rejection tests only; no simulation claims."""
    s = dict(cycle=4, part_id='TUBE_01', attempt=2, group='SORT', phase='RETRACT_OPEN', end=140088)
    row = dict(cycle=4, group='SORT', phase='RETRACT_OPEN', step=140088, path='/World/TUBE_01',
               mass_kg=3.94, profile='abc', vertices=964)
    profile = dict(mass_kg=3.94, profile_sha256='abc', vertices=964)
    check_body(row, s, s['end'], profile)
    seat = [1.,2.,3.]
    good = dict(kind='parked', slot='SHIPPING2', center_m=seat, axis=[1.,0.,0.],
                pads_n=[0.,0.], support_n=[10.,10.,10.,10.])
    standby(good, seat, 'SHIPPING2', False)
    wrong = {'phase':'REST_ON_JIG', 'cycle':1, 'group':'LOAD', 'step':140087, 'path':'/World/TUBE_02',
             'mass_kg':.25, 'vertices':963, 'profile':'def'}
    wrong_rest = {'kind':'waiting', 'center_m':[1.,2.,3.004], 'slot':'REWELD', 'axis':[0.,1.,0.],
                  'pads_n':[.5,.5], 'support_n':[0.,0.,10.,10.]}
    for fields, test in [(wrong, lambda x:check_body(dict(row, **x), s, s['end'], profile)),
                         (wrong_rest, lambda x:standby(dict(good, **x), seat, 'SHIPPING2', False))]:
        for k,v in fields.items():
            try:
                test({k:v})
            except ValueError:
                continue
            raise AssertionError('accepted corrupt '+k)
    # A prior image or observation must not allow TUBE_01 to ship on attempt two.
    raw = dict(good, rack_n={good['slot']:good['support_n']}, clamp_n=[0.]*4,
               q_rad=[0.]*6, receiver_rad=[0.]*6)
    actual = dict(xyz=seat, axis=good['axis'], ref=seat, refaxis=good['axis'],
                  pads=good['pads_n'], rails=good['support_n'], clamps=raw['clamp_n'])
    def boundary():
        events = []
        for t in range(-30,1):
            packet = dict(id=key(s), source='fixture', acq=t, rx=t, front=20., rear=20.,
                          tilt=0., pad=0., locked=True, error=0.)
            events.append(dict(part=s['part_id'], attempt=2, cycle=4, group=s['group'], phase=s['phase'],
                               tick=s['end'], t=t, wall=s['end']+t, state='READY' if t<0 else 'GO',
                               policy='LIVE', fault='clean', arc=False, actual=actual, packets=[packet],
                               q=raw['q_rad'], q2=raw['receiver_rad'], proof=0, streak=31+t))
        return dict(grant=dict(fault='clean',held=0), prior=0, log=events)
    def inspect(b):
        gate_trace(s, b, [raw]*31, {good['slot']:seat}, good['slot'])
    inspect(boundary())
    bad_packets = dict(id=key(dict(s, attempt=1)), source='another', acq=-14, rx=-2, rear=0., locked=False)
    for name, value in bad_packets.items():
        bad = boundary()
        bad['log'][-1]['packets'][0][name] = value
        try:
            inspect(bad)
        except ValueError:
            continue
        raise AssertionError('accepted corrupted evidence '+name)
    return dict(synthetic_rejections=len(wrong)+len(wrong_rest)+len(bad_packets), simulated=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path)
    parser.add_argument('--self-test', action='store_true')
    opts = parser.parse_args()
    if opts.self_test == bool(opts.directory):
        parser.error('choose --self-test or one recording directory')
    try:
        result = self_test() if opts.self_test else replay(opts.directory)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, OSError, TypeError, IndexError, KeyError, EOFError, AssertionError) as exc:
        print(json.dumps(dict(verified=False, error=f'{type(exc).__name__}: {exc}')))
        raise SystemExit(1)
