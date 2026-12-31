"""Offline, read-only replay of a formed_auto Isaac recording.

python -B audit.py RUN_DIRECTORY
python -B audit.py --reference THREE_SHEET_REFERENCE_DIRECTORY

No controller, network, Isaac or equipment calls. The optional reference mode
only regression-tests replay on the prior three-fork recording. It cannot pass
as a continuous run. Requires NumPy, Pillow and the formed_parallel/tests
helpers. Inputs are trusted local recordings; this is a consistency check.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
from itertools import groupby
import json
import math
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
for candidate in (here.parent / 'formed_parallel' / 'tests', here / 'tests'):
    if (candidate / 'check_multi.py').is_file():
        sys.path.insert(0, str(candidate))
        break

import audit_bend
import check_multi as multi
import check_multi_optics as optical
import check_payload as single
from check_multi import GATES, key, part_key, occupied
from check_payload import HZ, WINDOW, ORDER, close, require, digest, read

ROLL = 3312
MOVES = {'SUPPLY', 'LOAD', 'DELIVER', 'RELOAD', 'BACK'}
ID = ('cycle', 'part_id', 'attempt', 'group', 'phase', 'begin', 'end', 'carrier')


@contextmanager
def recipe(module, **values):
    """Bind the legacy helpers' immutable recipe inputs for one CLI replay."""
    previous = {name: getattr(module, name) for name in values}
    try:
        vars(module).update(values)
        yield
    finally:
        vars(module).update(previous)


def manifest(rep, reference):
    count = len(rep['fixtures'])
    require(count == 3 if reference else 10 <= count <= 20, 'wrong lot size')
    parts = [f'TUBE_{i+1:02d}' for i in range(count)]
    gaps = {part: (22, 0, 65)[i % 3] for i, part in enumerate(parts)}
    require(rep['synthetic_gaps_mm'] == gaps, 'different injected omissions')
    passes, previous, terminal = [], {}, {}
    for n, c in enumerate(rep['cycles'], 1):
        part, attempt = c['part_id'], c['attempt']
        d, scan, w, slot = c['decision'], c['scan'], c['welding'], c['slot']
        require(type(attempt) is int and part in gaps and
                ((attempt == 1 and part not in previous)
                 or (attempt == 2 and previous.get(part) == 'REWORK')),
                f'foreign, repeated or unrequested attempt {part}/{attempt}')
        gap = gaps[part] if attempt == 1 else 0
        require(all((x['part_id'], x['attempt'], x['pipe_path']) == (part, attempt, '/World/'+part)
                    for x in (c, d, scan, *scan['observations']))
                and w['pipe_path'] == c['pipe_path'] and w['synthetic_gap_mm'] == gap
                and w['retained_original_bead'] is (attempt == 2)
                and scan['valid'] is d['valid'] is True
                and slot in rep['outputs'] and (slot == d['rack'] or
                    (reference and d['rack'] == 'SHIPPING' and slot == 'SHIPPING2')),
                f'bad identity, bead or destination in cycle {n}')
        if d['verdict'] == 'REWORK':
            pickup = c['rework_pickup']
            require(attempt == 1 and pickup['source_rack'] == 'REWELD'
                    and pickup['destination'] == 'AMR' and not pickup['errors'], 'repair collection')
        else:
            require(d['verdict'] in ('PASS', 'FAIL') and not c.get('rework_pickup'), 'bad disposition')
            terminal[part] = slot
        previous[part] = d['verdict']
        passes.append((part, attempt, gap, d['verdict'], slot))
        for name in ('loading', 'delivery', 'sorting', 'rework_pickup'):
            if name == 'rework_pickup' and d['verdict'] != 'REWORK':
                continue
            ctrl, mass = c[name], rep['mass_kg']
            close([ctrl[k] for k in ('mass_kg', 'minimum_bilateral_force_n',
                                     'minimum_rest_force_n', 'force_window_sec')],
                  [mass, .1*mass*9.81, .8*mass*9.81, WINDOW/HZ], f'{name} limits in cycle {n}')
    require([x[0] for x in passes if x[1] == 1] == parts and set(terminal) == set(parts),
            'missing sheet, open repair or wrong feed order')
    return gaps, passes, terminal


def schedule(plan, passes, runs, reference):
    """Resolve attempt identity and station exclusivity without fixed cycle indices."""
    end = max(s['end'] for s in plan)
    require(type(end) is int and 0 < end <= 100000 * len(passes), 'bad line duration')
    phases, by_cycle, busy = {}, defaultdict(list), {}
    owners = np.zeros(end+1, dtype=int)
    previous = 0
    for s in plan:
        n, g, p = part_key(s)
        a, b = s['begin'], s['end']
        require(type(n) is int and 1 <= n <= len(passes)
                and type(s['attempt']) is type(a) is type(b) is int and previous <= a < b
                and (s['part_id'], s['attempt']) == passes[n-1][:2], 'wrong phase identity or clock')
        previous = a
        require(s['carrier'] in (('A', 'B') if g in MOVES else (None,)), 'carrier '+key(s))
        if s['carrier']:
            require(a >= busy.get(s['carrier'], 0), 'double dispatch '+key(s))
            busy[s['carrier']] = b
        if not occupied(s):
            require((g == 'INDEX' and p == 'INDEX_BANK') or
                    (g == 'BACK' and p in ('BACK_EMPTY', 'BACK_STOCK', 'ENTER_STOCK', 'BYPASS_STOCK')),
                    'unknown empty movement')
        else:
            by_cycle[n].append(s)
            owners[a+1:b+1] += 1
        phases[n,g,p] = s  # last segment of a split return
    index = [s for s in plan if s['group'] == 'INDEX']
    require(len(index) == len(runs)-1 and owners[1:].min() >= 1, 'index count or unexplained gap')
    fresh = {part: n for n,(part,att,*_) in enumerate(passes,1) if att == 1}
    second = {part: n for n,(part,att,*_) in enumerate(passes,1) if att == 2}
    for i, run in enumerate(runs):
        n = fresh[run['part_id']]
        require(run['end'] - run['begin'] == ROLL and
                run['end'] <= phases[n,'SUPPLY','INFEED_SETTLE']['begin'], 'bad forming duration or handoff')
        if not i:
            require(run['end'] == 0, 'initial forming clock')
        else:
            prev = fresh[runs[i-1]['part_id']]
            move = index[i-1]
            require(move['cycle'] == n and phases[prev,'SUPPLY','INFEED_RETRACT']['end']
                    <= move['begin'] < move['end'] <= run['begin'], 'fork not released before refill')
    weld_free = scan_free = 0
    for n, (part, att, _, verdict, slot) in enumerate(passes, 1):
        seq = by_cycle[n]
        order = {g: names for g,names in ORDER.items() if g != 'SUPPLY' or att == 1}
        if any(s['group'] == 'RESET' for s in seq):
            order['RESET'] = multi.RESET + (' SEEK_REWELD' if verdict == 'REWORK' else '')
        if verdict == 'REWORK':
            order.update(RELOAD=multi.RELOAD,
                         BACK='BACK_LOADED' if reference else 'BACK_LOADED BACK_LOADED')
            reload = phases[second[part],'LOAD','APPROACH_OPEN']
            require(reload['begin'] == seq[-1]['end'] and reload['carrier'] == seq[-1]['carrier'],
                    'disconnected loaded return '+part)
        require([(s['group'], s['phase']) for s in seq] ==
                [(g,p) for g,names in order.items() for p in names.split()], f'cycle {n} phase order')
        for x, y in zip(seq, seq[1:]):
            require(x['end'] == y['begin'] or (x['end'] < y['begin'] and
                    (y['phase'] == 'SEEK_REWELD' or
                     (x['phase'], y['phase']) in (('UNCLAMP','PICK_APPROACH'), ('AMR_CLEAR','TRANSPORT')))),
                    'time overlap or unexplained idle before '+key(y))
            if x['carrier'] and y['carrier']:
                require(x['carrier'] == y['carrier'], 'mid-transport reassignment '+key(y))
        require(weld_free <= phases[n,'LOAD','APPROACH_OPEN']['begin']
                and scan_free <= phases[n,'DELIVER','UNLOAD_APPROACH']['begin'], 'station double allocation')
        weld_free = phases[n,'DELIVER','AMR_CLEAR']['end']
        scan_free = phases[n,'SORT','RETRACT_OPEN']['end']
    return phases, end, owners


def journal(path, rep):
    rows = [json.loads(line) for line in path.with_suffix('.events.jsonl').read_bytes().splitlines()]
    require(rows[0]['event'] == 'RUN_STARTED' and rows[-1]['event'] == 'REPORT_SAVED'
            and rows[-1]['status'] == rep['status'], 'incomplete journal')
    plan, cycles = rep['sequence'], rep['cycles']
    started, done, picked, placed = {}, {}, [], []
    time, occupied_slots = -ROLL, {}
    for e in rows:
        event = e['event']
        if event in ('PHASE_STARTED', 'PHASE_DONE'):
            i = e['number']
            tick = e['begin'] if event == 'PHASE_STARTED' else e['end']
            require(type(i) is int and 0 <= i < len(plan) and tick >= time
                    and all(e[k] == plan[i][k] for k in ID)
                    and i not in done and ((i in started) == (event == 'PHASE_DONE')),
                    'wrong journal phase '+str(i))
            (started if event == 'PHASE_STARTED' else done)[i] = e
            time = tick
            if event == 'PHASE_STARTED' and e['group'] == 'SORT':
                require(picked[e['cycle']-1][0] == e['part_id'], 'sort started without decision')
            if event == 'PHASE_DONE' and (e['group'],e['phase']) == ('RELOAD','AMR_CLEAR'):
                require(occupied_slots.pop('REWELD') == e['part_id'], 'wrong reload event')
        elif event == 'RACK_SELECTED':
            c = cycles[len(picked)]
            require(e['cycle'] == len(picked)+1 and e['slot'] == c['slot']
                    and e['slot'] not in occupied_slots and time <= c['scan_step']
                    and any(i not in done and s['cycle'] == e['cycle'] and s['phase'] == 'RGB_SCAN'
                            for i,s in started.items())
                    and all(e[k] == c['decision'][k] for k in ('part_id','attempt','verdict','score','rack')),
                    'wrong rack selection')
            picked.append((e['part_id'], e['slot']))
            time = c['scan_step']
        elif event == 'RACK_CONFIRMED':
            placed.append((e['part_id'], e['slot']))
            occupied_slots[e['slot']] = e['part_id']
            require(placed == picked and e['occupancy'] == occupied_slots
                    and any(i not in done and s['cycle'] == len(placed)
                            and (s['group'],s['phase']) == ('SORT','RETRACT_OPEN')
                            for i,s in started.items()), 'wrong rack confirmation')
        elif event == 'OUTFEED':
            require(e['slot'] in ('SHIPPING','REJECT') and occupied_slots.pop(e['slot']) == e['part_id']
                    and any(i not in done and s['part_id'] == e['part_id']
                            and s['phase'] == 'EMPTY_TO_DOCK' and s['end'] == e['tick']
                            for i,s in started.items()), 'wrong outfeed')
        elif event == 'EXCEPTION':
            raise ValueError('exception in run journal')
    require(len(started) == len(done) == len(plan) and picked == placed and len(placed) == len(cycles),
            'journal coverage')
    require(rep['occupancy'] == occupied_slots, 'journal rack discrepancy')
    for label, field in (('FORMING_STARTED','begin'), ('FORMING_FINISHED','end')):
        require([(e['part'],e['tick']) for e in rows if e['event'] == label] ==
                [(r['part_id'],r[field]) for r in rep['forming']['runs']], 'forming journal mismatch')
    return done, rows


def formation(root, rep, parts):
    """Recover shell vertices, mass, inertia, seam and handoff from the bend record."""
    path = root/'bend.json'
    bend = read(path)
    free, sha = audit_bend.verify(bend), digest(path)
    form = read(root/'forming.json')
    require(form == rep['forming'] and form['body_paths'] == ['/World/'+p for p in parts]
            and len(form['runs']) == len(rep['fixtures']) ==
            len(rep['feeders']) == len(parts), 'incomplete forming evidence')
    cfg, end, seam = bend['config'], bend['steps'][-1], rep['seam']
    z = (end['xy'][-1][1] - .5*cfg['t']*math.cos(end['theta'][-1]))*.001
    close(seam['joint_midpoint_local_m'], [0., 0., z], 'seam midpoint')
    close(seam['outer_opening_mm'], free['residual_outer_gap_mm'], 'outer gap', 1.e-5)
    close(seam['length_m'], cfg['width']*.001, 'seam length')
    start = rep['shell_start_m']
    profiles = {}
    for i, part in enumerate(parts):
        run, f, feed = form['runs'][i], rep['fixtures'][i], rep['feeders'][i]
        body = '/World/'+part
        info = run['info']
        link = info['continuity']
        require(run['part_id'] == part and (run['end']-run['begin']) == ROLL
                and run['duration_s'] == (run['end']-run['begin'])/HZ
                and run['body_paths'] == info['parts'] == [body]
                and feed['block_path'] == f['block_path'] == body
                and f['pipe_attachment'] is False and f['pipe_pose_writes_during_test'] is False
                and info['physics_pose_writes'] == 0 and info['bend_sha256'] == sha
                and info.get('initial_transforms_written', 0) == int(i>0)
                and info['display_clock_only'] is (i == 0)
                and link['released_profile'] is True and link['max_point_discontinuity_m'] == 0
                and 0 <= link['max_world_discontinuity_m'] <= 1.e-6, 'bad handoff '+part)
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
            require(row['frame'] == frame and max(0,j) <= s['bend_index'] < len(bend['steps'])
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


def clocks(root, rep, steps, owners):
    plant = read(root/'plant.json')
    require(plant == rep['revalidation'] and plant['policy'] == 'LIVE', 'controller mismatch')
    expected = sorted((s for s in rep['sequence'] if part_key(s)[1:] in GATES), key=lambda s:s['end'])
    grants = plant['gates']
    require(len(grants) == len(expected), 'incorrect grant count')
    additions = np.zeros(steps+1, dtype=int)
    prior = 0
    by_id = {}
    ordered = {key(s):s for s in expected}
    require(len(ordered) == len(grants) and [g['scheduled'] for g in grants] ==
            [s['end'] for s in expected], 'duplicate boundaries or grant order')
    for g in grants:
        s = ordered.pop(g['key'])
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
    close(plant['total_s'], (steps+prior+ROLL)/HZ, 'double counted forming intervals')
    last_wall = -1
    for line in (root/'gates.jsonl').read_bytes().splitlines():
        event = json.loads(line)
        require(event['wall'] >= last_wall, 'non-monotone gate log')
        last_wall = event['wall']
        if event['fault'] == 'clean':
            packet, = event['packets']
            require(packet == dict(event['truth'],id=event['key'],source='fixture',
                                   acq=event['t'],rx=event['t']), 'wrong clean packet')
        by_id[event['key']]['log'].append(event)
    after = np.arange(steps+1)+np.cumsum(additions)
    return by_id, after-additions, after


def rest(t, seat, direction, settling=False):
    force, pads, axis = t['support_n'], t['pads_n'], t['axis']
    require(math.dist(t['center_m'], seat) <= .003 and len(force) == 4 and len(pads) == 2
            and all(0 <= x < math.inf for x in force+pads)
            and max(pads) <= .01 and (settling or min(sum(force[:2]),sum(force[2:])) >= .01)
            and abs(math.hypot(*axis)-1) <= .001
            and sum(a*b for a,b in zip(axis,direction,strict=True)) > math.cos(math.radians(2)),
            'idle workpiece moved or lost support')


def orientation(s, block, prior):
    """Signed material axis in each station frame. Travel yaw is checked in phase_table."""
    _,g,p = part_key(s)
    rot = block['pose'][:,:3,:3]
    if p not in ('TRANSPORT','SUPPLY_TRANSPORT','BACK_LOADED'):
        receiver = g in ('CLEAR','VISION','SORT','RESET','RELOAD') or (
            g == 'DELIVER' and p in ORDER['DELIVER'].split()[8:])
        cosine = -rot[:,0,1] if receiver else rot[:,1,1]
        require(cosine.min() >= math.cos(math.radians(2)), 'wrong station axis '+key(s))
    # One 2 degree discontinuity at 120 Hz would be 240 deg/s, far above
    # the prescribed transport yaw. Do not apply it across unobserved idle roll.
    r = rot if prior is None else np.concatenate(([prior],rot))
    delta = np.linalg.norm(np.diff(r,axis=0),axis=(1,2)).max(initial=0.)
    max_deg = math.degrees(2*math.asin(min(1.,delta/math.sqrt(8.))))
    require(max_deg <= 2., 'body orientation jumped '+key(s))
    return max_deg, rot[-1].copy()


def fleet_metrics(rep, docks, loaded):
    """Recompute swept separation for linear interpolation between measured ticks."""
    rel = docks[:,1,:2] - docks[:,0,:2]
    d = np.diff(rel,axis=0)
    den = np.sum(d*d,axis=1)
    along = np.divide(-np.sum(rel[:-1]*d,axis=1),den,out=np.zeros_like(den),where=den>0.)
    nearest = rel[:-1] + np.clip(along,0.,1.)[:,None]*d
    gap = float(np.linalg.norm(nearest,axis=1).min())
    radius,clearance = (rep['supply_route'][k] for k in ('sweep_radius_m','clearance_m'))
    fleet = rep['fleet']
    require(fleet['samples'] == len(docks) and gap >= 2*radius+clearance >= 1.714,
            'wrong carrier sample count or fleet clearance')
    close([fleet['min_center_distance_m'],fleet['min_envelope_gap_m'],
           fleet['min_center_distance_required_m'],rep['fleet_plan']['min_center_distance_required_m']],
          [gap,gap-2*radius,2*radius+clearance,2*radius+clearance], 'swept clearance mismatch',1.e-6)
    step = np.linalg.norm(np.diff(docks[:,:,:2],axis=0),axis=2)
    yaw = np.abs(np.diff(np.unwrap(docks[:,:,3],axis=0),axis=0))
    require(step.max()*HZ <= 1.55 and yaw.max()*HZ <= 2. and
            np.abs(docks[:,:,2]-rep['mobile_seat_m'][2]).max() <= .001,
            'AMR pose discontinuity')
    moves = np.zeros_like(loaded)
    for s in rep['sequence']:
        if s['group'] == 'BACK' or s['phase'] in ('SUPPLY_TRANSPORT','TRANSPORT'):
            a,b,c = s['begin']-1,s['end']-1,int(s['carrier']=='B')
            require(a >= 0 and step[a:b,c].sum() > 1., 'missing carrier translation '+key(s))
            moves[a+1:b+1,c] = True
    require(step[~moves[1:]].max(initial=0.) <= 1.e-5 and yaw[~moves[1:]].max(initial=0.) <= 1.e-5,
            'carrier moved outside assigned motion')
    simultaneous = int(np.count_nonzero(((step > 1.e-6) & loaded[:-1] & loaded[1:]).all(axis=1)))
    return dict(min_amr_separation_m=gap,min_amr_envelope_gap_m=gap-2*radius,
                simultaneous_loaded_translation_s=simultaneous/HZ,
                transport_distance_m=dict(zip('AB',step.sum(axis=0).tolist())))


def cycle_result(t, c, n, weight, slot, refs, seam):
    picks = single.motions(t, weight, slot, refs)
    result = dict(cycle=n, part=c['part_id'], attempt=c['attempt'],
                  simulated_gap_mm=c['welding']['synthetic_gap_mm'], verdict=c['decision']['verdict'],
                  slot=slot, transfers=picks, outbound=single.transport(t,'DELIVER','TRANSPORT'),
                  seam=single.seam_evidence(t, c, seam))
    if c['attempt'] == 1:
        result.update(fork_to_amr=multi.fork_transfer(t, weight),
                      inbound=single.transport(t,'SUPPLY','SUPPLY_TRANSPORT'))
    if c['decision']['verdict'] == 'REWORK':
        picks.append(multi.reload_transfer(t, weight, refs['REWELD']))
        result['loaded_return'] = single.transport(t,'BACK','BACK_LOADED')
    return result


def streams(path, rep, profiles, phases, steps, grants, before, after, refs, events, reference):
    """Join nominal world ticks to active bodies. Drop large arrays at each cycle end."""
    plan, parts = rep['sequence'], list(profiles)
    starts, final, expected = defaultdict(list), {}, set()
    active, parked, tables = {}, {}, defaultdict(dict)
    for i,s in enumerate(plan):
        if occupied(s):
            name = f'{i:04d}.jsonl.gz'
            starts[s['begin']+1].append((i,s,path.with_suffix('.ticks')/name))
            expected.add(name)
            final[s['cycle']] = s['end']
    require({p.name for p in path.with_suffix('.ticks').glob('*.jsonl.gz')} == expected, 'phase file list')
    checks = {(*part_key(row),row['step']):row for row in rep['body_checks']}
    require(len(checks) == len(rep['body_checks']) == len(expected), 'body evidence count')
    frames = {r['tick']:dict(part_id=run['part_id'], frame=r['frame'], phase=r['sample']['phase'])
              for run in rep['forming']['runs'][1:] for r in run['samples']}
    archived, ended, outputs, prev, centers, results = {}, {}, {}, {}, {}, {}
    peak, start_error = defaultdict(float), {}
    peak_angle, rotation = defaultdict(float), {}
    standby, masses, placements = defaultdict(Counter), defaultdict(list), []
    docks = np.empty((steps, 2, 4))
    bank = np.empty((steps, len(parts) if reference else 1, 3))
    loaded = np.zeros((steps,2), dtype=bool)
    count = 0
    try:
        with gzip.open(path.with_suffix('.world.gz')) as world:
            for tick in range(1, steps+1):
                line = next(world, None)
                require(line is not None, f'missing world tick {tick}')
                w = json.loads(line)
                require(w['step'] == tick and w['tubes'].keys() <= profiles.keys()
                        and len(w['forks_m']) == bank.shape[1] and len(w['carriers']) == 2
                        and w.get('forming') == frames.get(tick), f'world clock {tick}')
                docks[tick-1], bank[tick-1] = w['carriers'], w['forks_m']
                for i,s,file in starts.get(tick, ()):
                    part = s['part_id']
                    require(part not in active, 'concurrent manipulation of '+part)
                    active[part] = (i,s,gzip.open(file),[])
                for j, part in enumerate(parts):
                    t = w['tubes'].get(part)
                    handed = profiles[part]['handoff_tick']
                    if tick <= handed:
                        require(part not in active and (t is None or t == {'kind':'pending'}),
                                'premature activation '+part)
                        continue
                    if t is None or t['kind'] == 'archived':
                        if part not in archived:
                            s = prev[part]
                            slot = parked.pop(part)
                            require(part not in active and slot in ('SHIPPING','REJECT')
                                    and s['phase'] == 'EMPTY_TO_DOCK' and tick > s['end'],
                                    'premature outfeed '+part)
                            archived[part] = slot
                            ended[part] = tick-1
                            outputs[part]['last_seen_tick'] = tick-1
                        require(t is None or (t.get('slot',archived[part]) == archived[part]
                                and 'center_m' not in t and 'axis' not in t), 'invalid archived evidence')
                        continue
                    require(part not in archived, 'reintroduced archived body '+part)
                    pos = t['center_m']
                    if part not in centers:
                        err = math.dist(pos,rep['shell_start_m'])
                        require(tick == handed+1 and err < .003, 'first physics observation '+part)
                        start_error[part] = err
                    else:
                        step = math.dist(pos,centers[part])
                        require(step <= 1.55/HZ, f'unexplained workpiece jump {tick} {part}')
                        peak[part] = max(peak[part],step)
                    centers[part] = pos
                    fork = w['forks_m'][j if reference else 0]
                    if part not in active:
                        slot, kind = parked.get(part), t['kind']
                        if slot:
                            multi.standby(t, refs[slot], slot, False)
                            require(t['axis'][0] < 0., 'parked orientation')
                        elif part not in prev:
                            multi.standby(t, fork, None, tick <= handed+WINDOW)
                        elif prev[part]['phase'] == 'UNCLAMP':
                            require(kind == 'jig' and t.get('slot') is None, 'idle jig ownership')
                            rest(t,refs['source_n'],[0.,1.,0.])
                        else:
                            car = prev[part]['carrier']
                            require(prev[part]['phase'] == 'AMR_CLEAR' and kind == 'cradle'
                                    and t['slot'] == car, 'unassigned active part '+part)
                            x,y,z,yaw = w['carriers'][int(car=='B')]
                            rest(t,[x,y,z],[-math.sin(yaw),math.cos(yaw),0.])
                        standby[part][kind] += 1
                        rotation.pop(part,None)
                        continue
                    i,s,f,rows = active[part]
                    n,g,p = part_key(s)
                    raw = next(f,None)
                    require(raw is not None, f'missing active row {part} {tick}')
                    r = json.loads(raw)
                    rows.append(r)
                    count += 1
                    car = int(s['carrier']=='B')
                    require((r['group'],r['phase']) == (g,p) and abs(r['time_s']*HZ-tick) < 1.e-6
                            and r['wall_step'] == before[tick] and t['kind'] == 'active'
                            and t['slot'] is None and t['support_n'] == []
                            and all(t[x] == r[x] for x in ('center_m','axis','pads_n'))
                            and all(w[x] == r[x] for x in ('q_rad','receiver_rad'))
                            and w['carriers'][car] == r['cradle_m']+[r['yaw_rad']]
                            and set(r['rack_n']) == set(rep['outputs'])
                            and (g != 'SUPPLY' or r['infeed_m'] == fork),
                            f'world or phase mismatch {part} {tick}')
                    if p in ('TRANSPORT','SUPPLY_TRANSPORT','BACK_LOADED'):
                        loaded[tick-1,car] = True
                    if tick != s['end']:
                        continue
                    require(next(f,None) is None and events[i]['last'] == r, 'extra or divergent row '+key(s))
                    f.close()
                    del active[part]
                    prev[part] = s
                    c = rep['cycles'][n-1]
                    slot = c['slot']
                    block = multi.phase_table(s, rows, refs)
                    angle, rotation[part] = orientation(s,block,rotation.get(part))
                    peak_angle[part] = max(peak_angle[part],angle)
                    if (g,p) in tables[n]:
                        require(p == 'BACK_LOADED', 'duplicate segment')
                        old = tables[n][g,p]
                        block = {k:np.concatenate((old[k],v)) for k,v in block.items()}
                    tables[n][g,p] = block
                    if p == 'AMR_CLEAR':
                        require(single.saddles(block['cradle_n']).min() > .01 and
                                np.linalg.norm(block['center_m']-block['cradle_m'],axis=1).max() <= .003,
                                'unsupported waiting AMR '+key(s))
                    live = checks[n,g,p,after[tick]]
                    multi.check_body(live, s, after[tick], profiles[part])
                    masses[part].append(live['mass_kg'])
                    if (g,p) in GATES:
                        multi.gate_trace(s, grants[key(s)], rows, refs, slot)
                    if (g,p) == ('SORT','RETRACT_OPEN'):
                        require(part not in parked and slot not in parked.values(), 'occupied destination')
                        parked[part] = slot
                        force = r['rack_n'][slot]
                        placement = dict(part=part, attempt=c['attempt'], slot=slot, placed_tick=tick,
                                         error_mm=1000*math.dist(pos,refs[slot]),
                                         saddle_N=[sum(force[:2]),sum(force[2:])])
                        placements.append(placement)
                        if slot != 'REWELD':
                            outputs[part] = placement
                    if (g,p) == ('RELOAD','AMR_CLEAR'):
                        require(parked.pop(part) == 'REWELD', 'empty rework rack')
                    if tick == final[n]:
                        results[n] = cycle_result(tables.pop(n), c, n, profiles[part]['mass_kg']*9.81,
                                                  slot, refs, rep['seam'])
            require(next(world,None) is None and not active and not tables, 'extra or incomplete world evidence')
    finally:
        for _,_,f,_ in active.values():
            f.close()
    require({v:k for k,v in parked.items()} == rep['occupancy'] and
            archived == ({} if reference else rep['archived'])
            and set(outputs) == set(profiles) == set(archived) | set(parked), 'terminal occupancy mismatch')
    require(np.isfinite(bank).all() and np.isfinite(docks).all(), 'invalid fleet sample')
    for i,part in enumerate(parts):
        profile, run = profiles[part], rep['forming']['runs'][i]
        profile.update(phase_end_checks=len(masses[part]), live_mass_range_kg=[min(masses[part]),max(masses[part])],
                       identity_ticks=ended.get(part,steps)-profile['handoff_tick'],
                       first_step_error_mm=start_error[part]*1000, max_center_step_mm=peak[part]*1000,
                       max_active_orientation_step_deg=peak_angle[part],
                       standby_ticks=dict(standby[part]))
        fork = bank[:,i if reference else 0]
        pos = rep['feeders'][0]['initial_fork_m']
        close(fork[run['end']], pos, 'fork at handoff '+part, .001)
        if i:
            move = next(s for s in plan if s['part_id'] == part and s['group'] == 'INDEX')
            a,b = fork[move['begin']-1],fork[move['end']-1]
            require(math.dist(a,b) > .1 and (reference or (math.dist(a[:2],b[:2]) <= .001
                    and b[2] > a[2])), 'empty fork return '+part)
            require(np.linalg.norm(fork[run['begin']-1:run['end']]-pos,axis=1).max()
                    <= 1.e-5, 'fork moved during forming')
    fleet = fleet_metrics(rep,docks,loaded)
    return [results[n] for n in range(1,len(rep['cycles'])+1)], dict(
        active_rows=count, identities=sum(p['identity_ticks'] for p in profiles.values()),
        phase_end_checks=len(checks), **fleet, placements=placements,
        terminal_slots=parked, archived=archived, retained_parts=len(parked))


def allocation(rep, d, rows, terminal, phases):
    """Audit observed scan → dispatch event → selected carrier → actual phase."""
    plan = rep['sequence']
    require((d['n'],d['policy'],d['hz'],d['begin'],d['end']) ==
            (len(terminal),'dynamic',HZ,-ROLL,max(s['end'] for s in plan))
            and d['fleet'] == rep['fleet_plan'] and d['fleet']['static_route_verified'] is True
            and d['forming'] == [{k:r[k] for k in ('part_id','begin','end')} for r in rep['forming']['runs']],
            'dynamic plan or lot mismatch')
    for a,b in zip(plan,d['sequence'],strict=True):
        actual = dict(a)
        if 'motion_end' in actual:
            require(a['group'] == 'DELIVER' and a['phase'] == 'AMR_CLEAR'
                    and a['end'] == phases[a['cycle'],'DELIVER','TRANSPORT']['begin']
                    and a['begin'] < a['motion_end'] < a['end'], 'wrong dispatch hold')
            actual['end'] = actual.pop('motion_end')
        require(actual == b, 'unexpected nominal schedule change '+key(a))
    need, scans, outfeed = {}, [], {}
    for n,(c,o,s) in enumerate(zip(rep['cycles'],d['orders'],rep['observations'],strict=True),1):
        part, att, slot = c['part_id'], c['attempt'], c['slot']
        tick = phases[n,'VISION','RGB_SCAN']['end']
        require(s == dict(c['decision'], gap_mm=c['scan']['gap_mm'], tick=tick)
                and (o['part_id'],o['attempt'],o['tick'],o['decision']['verdict']) ==
                    (part,att,tick,c['decision']['verdict']), 'dispatch input differs from scan')
        scans.append(tick)
        if att == 1:
            need[part,att,'raw'] = phases[n,'SUPPLY','INFEED_SETTLE']
        if slot == 'REWELD':
            need[part,2,'repair'] = phases[n,'RELOAD','WRIST_RESTORE']
        elif (n,'RESET','EMPTY_TO_DOCK') in phases:
            outfeed[part] = slot, phases[n,'RESET','EMPTY_TO_DOCK']['end']
        need[part,att,'delivery'] = phases[n,'DELIVER','PICK_APPROACH']
    expected = d['dispatches']
    require(expected == rep['authorizations'] and len(expected) == len(need)
            and [r['tick'] for r in expected] == sorted(r['tick'] for r in expected), 'missing authorizations')
    authorized, delivered, seen = [], {}, set()
    issued = 0
    for e in rows:
        if e['event'] == 'RACK_SELECTED':
            seen.add((e['part_id'],e['attempt']))
        if e['event'] == 'DISPATCH':
            row = expected[issued]
            issued += 1
            require(e['dispatch'] == row and e['tick'] == row['tick'] and
                    e['observed_count'] == len(seen) == sum(t <= e['tick'] for t in scans),
                    'premature grant or wrong dispatch event')
            k = row['part_id'],row['attempt'],row['kind']
            phase = need.pop(k)
            require(e['tick'] <= phase['begin'] and phase['carrier'] == row['carrier'],
                    'wrong assigned carrier or late grant')
            if k[2] == 'repair':
                require((k[0],1) in seen, 'repair allocated without completed observation')
            authorized.append(phase)
        if e['event'] == 'PHASE_STARTED' and (e['group'],e['phase']) in (
                ('SUPPLY','INFEED_SETTLE'), ('RELOAD','WRIST_RESTORE'), ('DELIVER','PICK_APPROACH')):
            phase = plan[e['number']]
            require(phase in authorized, 'motion started before authorization')
            authorized.remove(phase)
        if e['event'] == 'OUTFEED':
            require(e['part_id'] not in delivered, 'duplicate outfeed')
            delivered[e['part_id']] = e['slot'],e['tick']
    require(not need and not authorized and delivered == outfeed
            and rep['archived'] == {p:x[0] for p,x in outfeed.items()},
            'missing authorized work or wrong outfeed')
    counts = Counter(terminal.values())
    require(rep['summary'] == dict(completed=len(terminal),passed=counts['SHIPPING'],failed=counts['REJECT'],
            inspections=len(scans),reworks=len(scans)-len(terminal),terminal=terminal), 'terminal mismatch')
    return dict(authorized=len(expected), by_carrier=Counter(r['carrier'] for r in expected),
                by_kind=Counter(r['kind'] for r in expected), auto_outfeeds=len(delivered))


def overlap(phases, forming):
    """Nominal station overlap and actual exposure instants within bend sample spans."""
    windows = []
    scans = [s for s in phases.values() if s['phase'] == 'RGB_SCAN']
    arcs = [s for s in phases.values() if s['phase'] == 'WELD']
    for f in forming[1:]:
        bends = [r['tick'] for r in f['samples'] if r['sample']['phase'] == 'BEND']
        for w in arcs:
            for s in scans:
                start = max(f['begin'],w['begin'],s['begin'])
                end = min(f['end'],w['end'],s['end'])
                if end <= start:
                    continue
                exposures = [s['begin']+t for t in multi.CAMERA if start < s['begin']+t <= end]
                windows.append(dict(forming=f['part_id'],welding=w['part_id'],inspection=s['part_id'],
                                    seconds=(end-start)/HZ,first_tick=start+1,last_tick=end,
                                    exposures=exposures,during_bend=[t for t in exposures
                                                                 if min(bends) <= t <= max(bends)]))
    return dict(three_station_seconds=sum(w['seconds'] for w in windows),
                exposures_during_arc_and_bend=sum(len(w['during_bend']) for w in windows),windows=windows)


def check_images(root, path, rep, gaps, passes):
    order = [(part,att) for part,att,*_ in passes]
    require({x.name for x in root.glob('pass_*.json')} == {f'pass_{n}.json' for n in range(1,len(order)+1)}
            and len(list(path.with_suffix('.rgb').glob('*/sensor/*.png'))) == len(order)*5,
            'missing or unexpected pass records or images')
    with recipe(optical, ORDER=order, GAPS_MM=gaps):
        edge = optical.verify_profile(root,rep)
        measurements = [optical.check_pass(root,path,rep,n,c,edge) for n,c in enumerate(rep['cycles'],1)]
    verdicts = [x['inspection']['verdict'] for x in measurements]
    require(verdicts == [p[3] for p in passes], 'decision mismatch')
    return dict(image_count=sum(len(x['inspection']['observations']) for x in measurements),
                verdicts=verdicts,counts=Counter(verdicts),passes=measurements)


def replay(root, reference=False):
    root = Path(root)
    prefix = 'formed_line' if reference else 'formed_auto'
    paths = list(root.glob(prefix+'_*.json'))
    require(len(paths) == 1, 'expected one '+prefix+' report')
    path = paths[0]
    rep = read(path)
    status = 'PASSED_SIMULATED_FORMED_PARALLEL' if reference else 'PASSED_SIMULATED_FORMED_AUTO'
    require(rep['status'] == status and not rep['errors'] and rep['dt_sec'] == 1/HZ,
            f'incomplete run {rep.get("status")} {rep.get("errors")}')
    if (root/'status').exists():
        require((root/'status').read_text().strip() == '0', 'nonzero simulator exit')
    gaps, passes, terminal = manifest(rep,reference)
    phases, steps, owners = schedule(rep['sequence'],passes,rep['forming']['runs'],reference)
    events, rows = journal(path,rep)
    dispatch = None
    if not reference:
        dispatch = allocation(rep,read(root/'dynamic.json'),rows,terminal,phases)
        dispatch['plan_sha256'] = digest(root/'dynamic.json')
    grants, before, after = clocks(root,rep,steps,owners)
    form = formation(root,rep,list(gaps))
    optics = check_images(root,path,rep,gaps,passes)
    refs = {k:v['center_stage_m'] for k,v in rep['outputs'].items()}
    refs.update(source_n=rep['fixtures'][0]['jig']['center_parent_m'],target_n=rep['station']['seat_m'])
    with recipe(multi, PASSES=passes):
        runs,physical = streams(path,rep,form['parts'],phases,steps,grants,before,after,refs,events,reference)
    transfers = [p for c in runs for p in c['transfers']]
    require(len(transfers) == 4*len(runs)+(len(runs)-len(gaps)), 'missing transfer')
    second = {p[0]:n for n,p in enumerate(passes,1) if p[1] == 2}
    rework = [dict(tube=part,rack_tick=phases[n,'SORT','RETRACT_OPEN']['end'],
                   reload_tick=phases[n,'RELOAD','AMR_CLEAR']['end'],
                   repair_tick=phases[second[part],'LOAD','APPROACH_OPEN']['begin']+1,
                   rack=terminal[part],retained_previous_bead=True)
              for n,(part,att,_,verdict,slot) in enumerate(passes,1) if verdict == 'REWORK']
    metrics = dict(grasp_release_pairs=len(transfers), min_lift_mm=min(p['lift_mm'] for p in transfers),
                   max_slip_mm=max(p['max_slip_mm'] for p in transfers),
                   max_release_error_mm=max(p['final_seat_error_mm'] for p in transfers),
                   weakest_pad_min_100ms_mean_N=min(p['weakest_pad_min_100ms_mean_N'] for p in transfers),
                   weld_passes=len(runs), arc_ticks=sum(c['seam']['arc_ticks'] for c in runs),
                   min_clamp_N=min(min(c['seam']['min_per_clamp_N']) for c in runs),
                   max_tracking_error_mm=max(c['seam']['max_tracking_error_mm'] for c in runs))
    return dict(verified=True,reference_only=reference,run=path.stem,report_sha256=digest(path),hz=HZ,
                workpieces=len(gaps),attempts=len(passes),nominal_ticks=steps,
                physics_ticks=int(after[-1]),held_ticks=int(after[-1]-steps),
                total_seconds_including_first_forming=rep['revalidation']['total_s'],
                boundary_grants=len(grants),boundary_samples=sum(len(b['log']) for b in grants.values()),
                holds=[b['grant'] for b in grants.values() if b['grant']['held']],
                forming=form,world=physical,rework=rework,metrics=metrics,dispatch=dispatch,
                overlap=overlap(phases,rep['forming']['runs']),cycles=runs,optics=optics,
                terminal_by_part=terminal,occupancy=rep['occupancy'],
                scope='Offline replay of recorded simulation. One shared bend solution. Mass and mesh at '
                      'phase ends. Commanded AMR drives. Synthetic bead and rendered RGB. Automatic outfeed '
                      'is removal after rack placement without a simulated shipment trajectory.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--reference',action='store_true',help='replay old three-sheet evidence only')
    args = parser.parse_args()
    try:
        result = json.dumps(replay(args.directory,args.reference),allow_nan=False,indent=2)
    except Exception as error:
        print(json.dumps(dict(verified=False,error=f'{type(error).__name__}: {error}')))
        return 1
    print(result)
    return 0


if __name__ == '__main__':
    sys.exit(main())
