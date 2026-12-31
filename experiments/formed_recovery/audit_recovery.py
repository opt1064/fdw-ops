"""Read-only verification of one 12-sheet recovery recording.

    python -B audit_recovery.py RUN_DIRECTORY > verified.json

No planner or simulator imports. Reuse the original independent audit for
forming, grasp, seam, RGB, rework, clearance, timing and assignment checks.
An alarm event alone cannot establish either a stop or a restart.
"""
import argparse
import gzip
import importlib.util
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('formed_auto_audit', BASE/'formed_auto'/'audit.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
require, read, digest, HZ = old.require, old.read, old.digest, old.HZ

SCENARIO = {
    'battery': ('A', 'TUBE_03', 60),
    'robot': ('weld_robot', 'TUBE_06', 30),
    'machine': ('forming', 'TUBE_10', 45),
}
EVENTS = ('FAULT_DETECTED', 'REPLANNED', 'RESOURCE_READY', 'RESUMED')


def phase(plan, part, attempt, group, name):
    hits = [s for s in plan if (s['part_id'],s['attempt'],s['group'],s['phase']) ==
            (part, attempt, group, name)]
    require(len(hits) == 1, f'expected one {part}/{attempt}/{group}/{name}')
    return hits[0]


def timing(d):
    """Derive release, infeed, obstruction and restart clocks from actual work."""
    seq, forming = d['sequence'], d['forming']
    require(d['n'] == 12 and d['hz'] == HZ and
            [r['part_id'] for r in forming] == [f'TUBE_{i:02d}' for i in range(1,13)],
            'expected one ordered 12-sheet lot')
    waits = {}
    for i,r in enumerate(forming):
        part = r['part_id']
        start = phase(seq,part,1,'SUPPLY','INFEED_SETTLE')['begin']
        slack = start-r['end']
        require(r['end']-r['begin'] == old.ROLL and (slack >= 2*HZ if i else slack == 0),
                'insufficient settling time '+part)
        waits[part] = slack/HZ
    fault = {f['kind']:f for f in d['faults']}
    require(len(d['faults']) == len(SCENARIO) and fault.keys() == SCENARIO.keys(),
            'expected exactly one of each outage')
    trigger = dict(battery=phase(seq,'TUBE_02',1,'VISION','RGB_SCAN')['end'],
                   robot=phase(seq,'TUBE_06',1,'RELEASE','UNCLAMP')['end'],
                   machine=phase(seq,'TUBE_07',2,'VISION','RGB_SCAN')['begin'])
    pickup = phase(seq,'TUBE_06',1,'DELIVER','PICK_APPROACH')
    supply = phase(seq,'TUBE_03',1,'SUPPLY','INFEED_SETTLE')
    retry = phase(seq,'TUBE_01',2,'DELIVER','PICK_APPROACH')
    delivery = phase(seq,'TUBE_01',2,'DELIVER','TRANSPORT')
    roll = forming[9]
    revised = dict(battery=supply['begin'],robot=pickup['begin'],machine=roll['begin'])
    restart = dict(battery=retry['begin'],robot=pickup['begin'],machine=roll['begin'])
    for kind,(resource,part,seconds) in SCENARIO.items():
        f = fault[kind]
        require((f['resource'],f['part_id']) == (resource,part) and
                all(type(f[k]) is int for k in ('begin','end','before','after')) and
                f['begin'] == trigger[kind] and f['end']-f['begin'] == seconds*HZ and
                f['begin'] <= f['before'] < f['end'] <= restart[kind] and
                f['resume'] == restart[kind] and f['after'] == revised[kind] and f['before'] < f['after'],
                'wrong trigger, duration or revised schedule for '+kind)
    a = fault['battery']
    require((a['from_carrier'],a['to_carrier'],supply['carrier'],retry['carrier'],delivery['carrier'])
            == ('A','B','B','A','A'), 'wrong battery reassignment or returning carrier')
    require(not any(s['carrier']=='A' and s['begin'] < retry['begin'] and s['end'] > a['begin']
                    for s in seq), 'A reserved during outage or earlier than claimed restart')
    require(not any(r['begin'] < roll['begin'] and r['end'] >= fault['machine']['begin']
                    for r in forming), 'former active during outage')
    return dict(faults=fault, restart=restart, fork_wait_seconds=waits,
                first_transport_end=delivery['end'], pickup_end=pickup['end'])


def release_checks(d,rows,checks):
    """Recover earliest feasible starts from cycle lengths and dock clearance.

    The 11 s weld-dock clearance is common to both policies. The proposed
    policy adds 2 s settling between release from the former and fork service.
    No scheduling algorithm is called here.
    """
    require(d['scenario']=='recovery' and d['adaptive'] is True and d['buffer_ticks']==2*HZ,
            'wrong production policy')
    assignments = [(e['dispatch']['part_id'],(n,e['tick'])) for n,e in enumerate(rows)
                   if e['event']=='DISPATCH' and e['dispatch']['kind']=='raw']
    grants = dict(assignments)
    starts = {e['part']:(n,e['tick']) for n,e in enumerate(rows) if e['event']=='FORMING_STARTED'}
    require(len(grants)==len(assignments)==len(starts)==12, 'missing sheet release or allocation')
    for r in d['forming'][1:]:
        p = r['part_id']
        require(grants[p][0] < starts[p][0] and grants[p][1] <= r['begin'] == starts[p][1],
                'forming before assignment '+p)
    sequence = d['sequence']
    def tick(p,att,group,name,field='begin'):
        return phase(sequence,p,att,group,name)[field]
    def lead(p,att,next_p):
        pick = tick(p,att,'DELIVER','TRANSPORT')-tick(p,att,'DELIVER','PICK_APPROACH')
        inbound = (tick(next_p,1,'SUPPLY','SUPPLY_DOCK','end')
                   -tick(next_p,1,'SUPPLY','INFEED_SETTLE'))
        return pick+11*HZ-inbound
    bypass = phase(sequence,'TUBE_02',1,'BACK','BYPASS_STOCK')
    faults = checks['faults']
    require((bypass['carrier'],bypass['begin'],bypass['end']) ==
            ('B',faults['battery']['begin'],faults['battery']['after']), 'unverified B bypass')
    before = dict(
        battery=tick('TUBE_01',2,'RELEASE','UNCLAMP','end')+lead('TUBE_01',2,'TUBE_03'),
        robot=max(faults['robot']['begin'],tick('TUBE_04',2,'BACK','BACK_EMPTY','end')),
        machine=tick('TUBE_09',1,'DELIVER','PICK_APPROACH')+lead('TUBE_09',1,'TUBE_10')
                -old.ROLL-2*HZ)
    require(all(faults[k]['before']==t for k,t in before.items()), 'incorrect pre-replan start')
    for i,r in enumerate(d['forming'][1:],2):
        # TUBE_07 is already rolling when the stop arrives. Its revised
        # infeed is delayed by exactly the unscheduled part of that stop.
        extra = 0
        if i == 7:
            f = faults['robot']
            require(r['begin'] < f['begin'] < r['end'], 'missing in-progress sheet at robot hold')
            extra = f['after']-f['before']
        require(tick(r['part_id'],1,'SUPPLY','INFEED_SETTLE')-r['end']==2*HZ+extra,
                'not the expected rolling release '+r['part_id'])
    return dict(first_formed_before_run=1,assigned_before_rolling=11,uninterrupted_sheet='TUBE_07',
                planned_before_alarm=before)


def journal(rows, checkpoints):
    """Match the alarm lifecycle to independent scan, dispatch and phase records."""
    seen = {kind:[] for kind in SCENARIO}
    assignments, starts, scan = [], {}, None
    last_tick = -old.ROLL
    for i,e in enumerate(rows):
        name = e['event']
        if name in EVENTS or name in ('DISPATCH','PHASE_STARTED','PHASE_DONE',
                                       'FORMING_STARTED','FORMING_FINISHED'):
            field = {'PHASE_STARTED':'begin','PHASE_DONE':'end'}.get(name,'tick')
            require(type(e[field]) is int and last_tick <= e[field],
                    f'non-monotone event {name} at line {i+1}')
            last_tick = e[field]
        if name in EVENTS:
            kind = e['fault']
            require(kind in SCENARIO and (e['resource'],e['part_id']) == SCENARIO[kind][:2]
                    and type(e['tick']) is int, 'foreign outage event')
            f = checkpoints['faults'][kind]
            require(all(v==e[k] for k,v in f.items() if k in e and k!='kind'),
                    'inconsistent event metadata '+kind)
            if name=='REPLANNED':
                require(all(k=='kind' or e.get(k)==v and k in e for k,v in f.items()),
                        'incomplete plan revision '+kind)
            if kind=='battery' and name in ('FAULT_DETECTED','RESOURCE_READY'):
                require(e.get('soc_pct')==(14 if name=='FAULT_DETECTED' else 80),
                        'different injected battery signal')
            seen[kind].append((i,name,e['tick']))
        elif name == 'RACK_SELECTED' and (e['part_id'],e['attempt']) == ('TUBE_02',1):
            scan = i
        elif name == 'DISPATCH':
            r = e['dispatch']
            if (r['part_id'],r['attempt'],r['kind']) == ('TUBE_03',1,'raw'):
                assignments.append((i,r['carrier'],e['tick']))
        elif name == 'PHASE_STARTED' and (e['group'],e['phase']) == ('DELIVER','PICK_APPROACH'):
            starts[e['part_id'],e['attempt']] = i,e['begin']
        elif name == 'FORMING_STARTED':
            starts[e['part'],0] = i,e['tick']
    target = dict(battery=('TUBE_01',2),robot=('TUBE_06',1),machine=('TUBE_10',0))
    for kind,events in seen.items():
        f = checkpoints['faults'][kind]
        start = checkpoints['restart'][kind]
        require([(name,t) for _,name,t in events] ==
                list(zip(EVENTS,(f['begin'],f['begin'],f['end'],start))),
                'incomplete or misordered fault lifecycle '+kind)
        index,tick = starts[target[kind]]
        require(tick == start and events[2][0] < index, 'work resumed before ready '+kind)
    require(len(assignments) == 1 and scan is not None and
            scan < seen['battery'][0][0] < seen['battery'][1][0] < assignments[0][0] and
            assignments[0][1:] == ('B',checkpoints['faults']['battery']['begin']),
            'reallocation absent or issued before observation and replan')
    return {k:[i+1 for i,_,_ in records] for k,records in seen.items()}


def check_feedback(path, checks, seat, after):
    """Examine every world sample of each hold and the resumed action.

    PHASE_STARTED.begin precedes its first physics sample. FORMING_STARTED
    itself coincides with the first forming frame. A release at the final
    blocked clock may therefore already have a forming frame.
    """
    faults, resume = checks['faults'],checks['restart']
    endpoints = dict(battery=checks['first_transport_end'],robot=checks['pickup_end'],
                     machine=resume['machine'])
    for k in SCENARIO:
        a,b = faults[k]['begin'],endpoints[k]
        require(after[b]-after[a] == b-a, 'unobserved additional steps across outage '+k)
    a0,r0,m0 = (faults[k]['begin'] for k in ('battery','robot','machine'))
    require(1 <= a0 < endpoints['battery'] < r0 < endpoints['robot'] < m0 <= endpoints['machine'],
            'overlapping measurement windows')
    a_drift = a_yaw = b_motion = a_motion = q_drift = q_motion = 0.
    min_rest = math.inf
    with gzip.open(path.with_suffix('.world.gz'),'rb') as stream:
        for tick,line in enumerate(stream,1):
            if tick < a0 or endpoints['battery'] < tick < r0 or endpoints['robot'] < tick < m0:
                continue
            w = json.loads(line)
            require(w['step'] == tick, 'lost feedback clock during outage')
            if tick <= endpoints['battery']:
                a,b = w['carriers']
                require(len(a)==len(b)==4 and all(map(math.isfinite,a+b)), 'invalid AMR feedback')
                if tick == a0:
                    parked,other = a,b
                if tick <= resume['battery']:
                    a_drift = max(a_drift, math.dist(a[:3],parked[:3]))
                    a_yaw = max(a_yaw,abs(math.remainder(a[3]-parked[3],math.tau)))
                    b_motion = max(b_motion,math.dist(b[:2],other[:2]))
                else:
                    a_motion = max(a_motion,math.dist(a[:2],parked[:2]))
            elif tick <= endpoints['robot']:
                q = w['q_rad']
                require(len(q)==6 and all(map(math.isfinite,q)), 'invalid weld-arm feedback')
                if tick == r0:
                    home = q
                delta = max(abs(x-y) for x,y in zip(q,home))
                if tick <= resume['robot']:
                    q_drift = max(q_drift,delta)
                    if tick > r0:
                        t = w['tubes']['TUBE_06']
                        require(t['kind']=='jig', 'lost waiting jig ownership')
                        old.rest(t,seat,[0.,1.,0.])
                        force = t['support_n']
                        min_rest = min(min_rest,sum(force[:2]),sum(force[2:]))
                else:
                    q_motion = max(q_motion,delta)
            else:
                require(w['tubes']['TUBE_10'] == {'kind':'pending'}, 'tube active before forming')
                if tick == resume['machine']:
                    require(w['forming']==dict(part_id='TUBE_10',frame=0,phase='SHEET'),
                            'missing resumed rolling observation')
                    break
                require(w.get('forming') is None, 'observed rolling before machine restart')
        else:
            raise ValueError('incomplete world evidence for recovery')
    require(a_drift <= .0001 and a_yaw <= .001 and b_motion > 1. and a_motion > 1.,
            'stationary A, moving B or resumed A not confirmed')
    require(q_drift <= .001 and q_motion > .01 and .01 <= min_rest < math.inf,
            'arm hold, jig support or resumed approach not confirmed')
    return dict(battery=dict(max_A_drift_mm=a_drift*1000,max_A_yaw_rad=a_yaw,
                             max_B_displacement_m=b_motion,resumed_A_displacement_m=a_motion),
                robot=dict(max_hold_delta_rad=q_drift,min_saddle_N=min_rest,
                           resumed_approach_delta_rad=q_motion),
                machine=dict(pending_ticks=resume['machine']-m0,restart_frame=0))


def replay(root):
    root = Path(root)
    paths = list(root.glob('formed_recovery_*.json'))
    require(len(paths)==1, 'expected exactly one formed_recovery recording')
    path = paths[0]
    d = read(root/'dynamic.json')
    checks = timing(d)
    rep = read(path)
    require(rep['status']=='PASSED_SIMULATED_FORMED_RECOVERY' and not rep['errors']
            and rep['dt_sec']==1/HZ, f'incomplete run {rep.get("status")} {rep.get("errors")}')
    require((root/'status').is_file() and (root/'status').read_text().strip()=='0',
            'unknown or nonzero simulator exit')
    require(rep['recovery']==[dict(f,held_ticks=f['end']-f['begin']) for f in d['faults']],
            'wrong controller outage record or blocked step count')
    gaps,passes,terminal = old.manifest(rep,False)
    phases,steps,owners = old.schedule(rep['sequence'],passes,rep['forming']['runs'],False)
    events,rows = old.journal(path,rep)
    dispatch = old.allocation(rep,d,rows,terminal,phases)
    dispatch['plan_sha256'] = digest(root/'dynamic.json')
    checks['journal_lines'] = journal(rows,checks)
    checks['forming_release'] = release_checks(d,rows,checks)
    grants,before,after = old.clocks(root,rep,steps,owners)
    form = old.formation(root,rep,list(gaps))
    optics = old.check_images(root,path,rep,gaps,passes)
    refs = {k:v['center_stage_m'] for k,v in rep['outputs'].items()}
    refs.update(source_n=rep['fixtures'][0]['jig']['center_parent_m'],target_n=rep['station']['seat_m'])
    checks['measurements'] = check_feedback(path,checks,refs['source_n'],after)
    with old.recipe(old.multi,PASSES=passes):
        runs,physical = old.streams(path,rep,form['parts'],phases,steps,grants,before,after,refs,events,False)
    transfers = [p for c in runs for p in c['transfers']]
    require(len(transfers)==4*len(runs)+(len(runs)-len(gaps)), 'incomplete transfer set')
    second = {p[0]:n for n,p in enumerate(passes,1) if p[1]==2}
    rework = [dict(tube=part,rack_tick=phases[n,'SORT','RETRACT_OPEN']['end'],
                   reload_tick=phases[n,'RELOAD','AMR_CLEAR']['end'],
                   repair_tick=phases[second[part],'LOAD','APPROACH_OPEN']['begin']+1,
                   rack=terminal[part],retained_previous_bead=True)
              for n,(part,att,_,verdict,slot) in enumerate(passes,1) if verdict=='REWORK']
    metrics = dict(grasp_release_pairs=len(transfers), min_lift_mm=min(p['lift_mm'] for p in transfers),
                   max_slip_mm=max(p['max_slip_mm'] for p in transfers),
                   max_release_error_mm=max(p['final_seat_error_mm'] for p in transfers),
                   weakest_pad_min_100ms_mean_N=min(p['weakest_pad_min_100ms_mean_N'] for p in transfers),
                   weld_passes=len(runs), arc_ticks=sum(c['seam']['arc_ticks'] for c in runs),
                   min_clamp_N=min(min(c['seam']['min_per_clamp_N']) for c in runs),
                   max_tracking_error_mm=max(c['seam']['max_tracking_error_mm'] for c in runs))
    return dict(verified=True,reference_only=False,run=path.stem,report_sha256=digest(path),hz=HZ,
                workpieces=len(gaps),attempts=len(passes),nominal_ticks=steps,
                physics_ticks=int(after[-1]),held_ticks=int(after[-1]-steps),
                total_seconds_including_first_forming=rep['revalidation']['total_s'],
                boundary_grants=len(grants),boundary_samples=sum(len(b['log']) for b in grants.values()),
                holds=[b['grant'] for b in grants.values() if b['grant']['held']],
                forming=form,world=physical,rework=rework,metrics=metrics,dispatch=dispatch,recovery=checks,
                overlap=old.overlap(phases,rep['forming']['runs']),cycles=runs,optics=optics,
                terminal_by_part=terminal,occupancy=rep['occupancy'],
                scope='Offline replay of a simulated line. Availability changes and battery levels '
                      'are injected. Measured carrier poses follow commanded drives. Robot hold '
                      'is at a supported jig. Rolling uses a shared recorded solution. RGB uses '
                      'synthetic beads. Rack outfeed removes a body after placement.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args = parser.parse_args()
    try:
        result = json.dumps(replay(args.directory),allow_nan=False,indent=2)
    except Exception as err:
        print(json.dumps(dict(verified=False,error=f'{type(err).__name__}: {err}')))
        return 1
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
