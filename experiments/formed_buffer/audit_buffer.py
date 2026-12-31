"""Read-only replay of one twelve-plate buffer and return-route experiment.

    python -B audit_buffer.py RUN_DIRECTORY > verified.json

No planner, vehicle or simulator imports. Reuse the predecessor's optical,
gate, stoppage and body checks but reconstruct the rolling permissions,
loaded return, berth wait and work in process from the recorded clocks.
"""
import argparse
from collections import Counter
import gzip
import importlib.util
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'audit_adaptive_base', BASE / 'formed_adaptive' / 'audit_adaptive.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
old, HZ = base.old, base.HZ
require, read, digest, phase = base.require, base.read, base.digest, base.phase
timing, journal = base.timing, base.journal
forecast_history, quote_checks = base.forecast_history, base.quote_checks
weld_occupancy, workshop, check_feedback = base.weld_occupancy, base.workshop, base.check_feedback
SCENARIO, EVENTS = base.SCENARIO, base.EVENTS

# Reference landmarks of this specific workshop, in metres and 120 Hz ticks.
ROUTE = [[34.6,4.4], [20.9,4.83], [20.9,10.1], [23.23,10.1]]
BAY, ENTER, CROSS = 4272, 588, 2676
SETTLE = 2 * HZ
SECOND_INFEED = 186 * HZ


def release_clock(seq, observed, number, restart):
    """Only use prior observed first-pass repairs available by the ordinary arc.

    The forecast merely reserves the fork. A positive scan must be available
    before the grant for a delayed release pegged to that repair's arc.
    """
    prev = f'TUBE_{number-1:02d}'
    normal = phase(seq, prev, 1, 'TRACE', 'WELD')['begin']
    if number == 2:
        return max(normal, SECOND_INFEED-old.ROLL-SETTLE), 'first_supply', []
    if number == 10:
        return restart, 'machine_restart', []
    history = sorted(int(p[-2:]) for (p, a), (tick, outcome) in observed.items()
                     if a == 1 and outcome == 'REWORK' and tick < normal)
    if len(history) < 2:
        return normal, 'fresh_arc', history
    gap = round((history[-1] - history[0]) / (len(history) - 1))
    predicted = history[-1] + gap
    if number != predicted + 2:
        return normal, 'fresh_arc', history
    target = f'TUBE_{predicted:02d}'
    tick, outcome = observed[target, 1]
    require(tick >= normal, 'forecast based on an already completed scan')
    if outcome != 'REWORK':
        # The forming grant precedes receipt of the end-of-tick scan.
        return tick+1, 'negative_scan', history
    arc = phase(seq,target,2,'TRACE','WELD')['begin']
    require(tick <= arc, 'repair arc before observation')
    return arc, 'repair_arc', history


def release_checks(d, rows, checks):
    """Cross-check grants against journal order, eligible arcs and free forks."""
    sequence = d['sequence']
    starts = [(i,e) for i,e in enumerate(rows) if e['event']=='FORMING_STARTED']
    grants = [(i,e) for i,e in enumerate(rows) if e['event']=='FORMING_GRANTED']
    assignments = [(i,e['dispatch']) for i,e in enumerate(rows)
                   if e['event']=='DISPATCH' and e['dispatch']['kind']=='raw']
    require(d.get('policy')=='dynamic' and d['scenario']=='buffer' and d['adaptive'] is True
            and d['buffer_ticks']==SETTLE and len(starts)==len(assignments)==12
            and len(grants)==11, 'bad policy or missing blank permission')
    observed, decisions = {}, {}
    for i,e in enumerate(rows):
        if e['event']=='RACK_SELECTED':
            key = e['part_id'],e['attempt']
            scan = phase(sequence,*key,'VISION','RGB_SCAN')
            require(key not in observed, 'duplicate optical decision')
            observed[key] = scan['end'],e['verdict']
            decisions[key] = i
    require(len(observed)==16, 'missing optical decision')
    early, ledger = [], []
    for i,(r,(n,s),(a,q)) in enumerate(zip(d['forming'],starts,assignments,strict=True)):
        p = r['part_id']
        supply = phase(sequence,p,1,'SUPPLY','INFEED_SETTLE')
        require(r['begin']==s['tick'] and s['part']==q['part_id']==p
                and q['carrier']==supply['carrier'] and q['attempt']==1
                and q['tick']<=supply['begin'], 'wrong blank or supply assignment '+p)
        if not i:
            require(s['tick']==-old.ROLL and r['end']==0,'wrong lot origin')
            continue
        m,grant = grants[i-1]
        previous = d['forming'][i-1]['part_id']
        index = phase(sequence,p,1,'INDEX','INDEX_BANK')
        retract = phase(sequence,previous,1,'SUPPLY','INFEED_RETRACT')
        pickup = phase(sequence,previous,1,'LOAD','RETRACT_OPEN')
        require(m<n and (grant['part'],grant['predecessor'],grant['tick']) ==
                (p,previous,s['tick']), 'wrong authorization, predecessor or release tick '+p)
        require(retract['end']<=index['begin']<index['end']<=s['tick']
                and pickup['end']<=s['tick'], 'fork unavailable or previous load not complete '+p)
        expected, reason, history = release_clock(sequence,observed,i+1,checks['restart']['machine'])
        require(expected==s['tick'], 'wrong buffer release '+p)
        used = [(f'TUBE_{x:02d}',1) for x in history]
        if reason in ('repair_arc','negative_scan'):
            used.append((f'TUBE_{i-1:02d}',1))
        require(all(decisions[k]<m for k in used), 'forming forecast used unseen scan '+p)
        if n<a:
            early.append(p)
        ledger.append(dict(part_id=p,ready_tick=r['end'],reason=reason,
                           prior_repairs=history,wait_s=(supply['begin']-r['end'])/HZ))

    def tick(p,att,group,name,field='begin'):
        return phase(sequence,p,att,group,name)[field]
    def duration(name):
        values={s['end']-s['begin'] for s in sequence if s['phase']==name}
        require(len(values)==1, 'inconsistent service length '+name)
        return values.pop()
    # Derive the docking offset from unaffected drives. The old option was:
    # empty A back to stock and empty B back to the weld dock, then A feeds.
    offset=tick('TUBE_02',1,'SUPPLY','SUPPLY_DOCK','end')-tick('TUBE_01',1,'DELIVER','TRANSPORT')
    require(offset==10*HZ,'unexpected dock clearance interval')
    pick=tick('TUBE_01',2,'DELIVER','TRANSPORT')-tick('TUBE_01',2,'DELIVER','PICK_APPROACH')
    inbound=tick('TUBE_03',1,'SUPPLY','SUPPLY_DOCK','end')-tick('TUBE_03',1,'SUPPLY','INFEED_SETTLE')
    faults=checks['faults']
    alarm=faults['battery']['begin']
    orig=max(tick('TUBE_01',2,'RELEASE','UNCLAMP','end'),alarm+duration('BACK_EMPTY'))
    before=dict(battery=max(alarm+duration('BACK_STOCK'),orig+pick+offset-inbound),
                robot=max([faults['robot']['begin']]+[s['end'] for s in sequence
                     if s['phase']=='BACK_EMPTY' and s['carrier']==faults['robot']['to_carrier'] and
                     s['begin']<=faults['robot']['begin']<s['end']]),
                machine=tick('TUBE_09',1,'TRACE','WELD'))
    bypass=phase(sequence,'TUBE_02',1,'BACK','BYPASS_STOCK')
    require((bypass['carrier'],bypass['begin'])==('B',alarm) and
            bypass['end']<=faults['battery']['after'], 'missing B bypass')
    require(all(faults[k]['before']==v for k,v in before.items()),
            'incorrect pre-replan start, expected '+repr(before))
    return dict(first_formed_before_run=1,grants=len(grants),formed_before_vehicle_grant=early,
                dock_offset_seconds=offset/HZ,planned_before_alarm=before,releases=ledger)


def repair_checks(d):
    """Verify observed decision → physical reload → direct route → second pass.

    Use the nominal AMR_CLEAR.end to avoid counting the wait for clearance
    twice. Its physical report end may include the hold until TRANSPORT.
    """
    seq = d['sequence']
    fleet = d['fleet']
    require([list(p) for p in fleet['repair_waypoints_m']]==ROUTE
            and fleet['repair_durations_s']==[BAY/HZ,ENTER/HZ]
            and fleet['bypass_stock_duration_s']==66.8, 'different loaded route or empty bypass')
    repairs = [r for r in d['dispatches'] if r['kind']=='repair']
    require(len(repairs)==4 and len({r['part_id'] for r in repairs})==4 and
            len([s for s in seq if s['phase']=='BACK_LOADED'])==8, 'incomplete repair set')
    details = []
    for r in repairs:
        p = r['part_id']
        scan = phase(seq,p,1,'VISION','RGB_SCAN')
        rack = phase(seq,p,1,'SORT','RETRACT_OPEN')
        pickup = phase(seq,p,1,'RELOAD','WRIST_RESTORE')
        exit = phase(seq,p,1,'RELOAD','AMR_CLEAR')
        first, second = [s for s in seq if s['phase']=='BACK_LOADED' and s['part_id']==p]
        load = phase(seq,p,2,'LOAD','APPROACH_OPEN')
        require(r['attempt']==2 and r['tick']==scan['end'] and r['carrier'] in ('A','B')
                and r['tick'] < rack['end']==pickup['begin'] < exit['end']==first['begin']
                and first['end']==second['begin'] and second['end']==load['begin']
                and all(s['carrier']==r['carrier'] for s in (pickup,exit,first,second,load)),
                'incorrect repair or discontinuous return '+p)
        require((first['end']-first['begin'],second['end']-second['begin'])==(BAY,ENTER),
                'wrong loaded route duration '+p)
        require(load['cycle']==scan['cycle']+2, 'deferred repair '+p)
        other = [s for s in seq if s['cycle']==scan['cycle']+1 and s['group']=='DELIVER']
        clear, = [s for s in other if s['phase']=='AMR_CLEAR']
        depart, = [s for s in other if s['phase']=='TRANSPORT']
        require(depart['carrier']!=r['carrier'] and
                depart['begin']==max(clear['end'],first['begin']+CROSS),
                'crossing reservation mismatch '+p)
        loss = round(max(0.,load['begin']/HZ-min(b['load_s'] for b in r['bids'])),3)
        require(r['age_s']==0 and r['credit_s']==60 and r['slot_loss_s']==loss<=60,
                'wrong repair priority '+p)
        details.append(dict(part_id=p,vehicle=r['carrier'],rack_to_load_s=(load['begin']-rack['end'])/HZ,
                            driving_s=(load['begin']-exit['end'])/HZ,
                            departure_held_s=(depart['begin']-clear['end'])/HZ,
                            crossing_release_s=(depart['begin']-first['begin'])/HZ,
                            repair_slot_loss_s=loss))
    return details


def track_check(rows, origin):
    """Check every measured loaded pose against the direct turn/drive corridor.

    Turns must remain at their waypoint. During a drive the projection must
    progress monotonically between the endpoints. The full replay also joins
    these same observations to the world log and payload support records.
    """
    require(origin == [24.31,10.1,.85], 'unexpected stage offset')
    a,b,c,e = ROUTE
    diagonal = math.atan2(a[1]-b[1],a[0]-b[0])
    legs = [(a,a,420,diagonal), (a,b,2052,diagonal),
            (b,b,420,math.pi/2), (b,c,960,math.pi/2),
            (c,c,420,0.), (c,e,588,0.)]
    rows = iter(rows)
    peak, ticks = 0., 0
    for start, end, span, yaw in legs:
        length = math.dist(start,end)
        ux,uy = [(y-x)/(length or 1.) for x,y in zip(start,end)]
        previous = 0.
        for i in range(span):
            sample = next(rows,None)
            require(sample is not None, 'missing loaded return position')
            x,y,_ = sample['cradle_m']
            px,py = x+origin[0]-start[0],y+origin[1]-start[1]
            along = px*ux+py*uy
            require(previous-.00001<=along<=length+.00001, 'unexpected route reversal')
            previous = along
            error = math.hypot(px-ux*along,py-uy*along)
            require(error<=.0001, 'outside direct route')
            peak = max(peak,error)
            if i==span-1 or length:
                require(abs(math.remainder(sample['yaw_rad']-yaw,math.tau))<=.0001,
                        'wrong heading on loaded segment')
            ticks+=1
        require(abs(previous-length)<=.0001, 'missed a return waypoint')
    require(ticks==BAY+ENTER and next(rows,None) is None, 'wrong number of return positions')
    return dict(samples=ticks,max_deviation_mm=peak*1000)


def return_feedback(path,rep,repairs):
    def samples(part):
        for i,s in enumerate(rep['sequence']):
            if s['part_id']==part and s['phase']=='BACK_LOADED':
                with gzip.open(path.with_suffix('.ticks')/f'{i:04d}.jsonl.gz','rb') as stream:
                    yield from map(json.loads,stream)
    for r in repairs:
        r['trajectory'] = track_check(samples(r['part_id']),rep['stage_origin_m'])


def inventory(d):
    """Time-weighted count from roll start to final SORT/RETRACT_OPEN.

    This is the common nominal production clock used by the paired analysis.
    Each tube stays in process through its repair, including its time on a rack.
    """
    seq = d['sequence']
    require(d['begin']==-old.ROLL and d['end']==max(s['end'] for s in seq), 'lot limits')
    intervals,changes = [],Counter()
    for f in d['forming']:
        p,t = f['part_id'],f['begin']
        complete = [s['end'] for s in seq if s['part_id']==p and s['group']=='SORT'
                    and s['phase']=='RETRACT_OPEN']
        require(complete and t < max(complete) <= d['end'], 'missing final placement '+p)
        end = max(complete)
        changes[t]+=1
        changes[end]-=1
        fork = phase(seq,p,1,'SUPPLY','INFEED_SETTLE')['begin']-f['end']
        intervals.append(dict(part_id=p,begin=t,end=end,fork_wait_s=fork/HZ))
    balance = peak = area = 0
    cursor = d['begin']
    for tick,delta in sorted(changes.items()):
        area += balance*(tick-cursor)
        cursor = tick
        balance += delta
        require(0<=balance<=d['n'], 'invalid WIP balance')
        peak = max(peak,balance)
    require(not balance and cursor==d['end'] and area==sum(x['end']-x['begin'] for x in intervals),
            'unclosed lot or inconsistent WIP area')
    return dict(nominal_ticks=d['end']-d['begin'],mean_wip=area/(d['end']-d['begin']),
                peak_wip=peak,fork_wait_s=sum(x['fork_wait_s'] for x in intervals),parts=intervals)



def replay(root):
    root = Path(root)
    paths = list(root.glob('formed_buffer_*.json'))
    require(len(paths)==1, 'expected exactly one formed_buffer recording')
    path = paths[0]
    d = read(root/'dynamic.json')
    checks = timing(d)
    rep = read(path)
    require(rep['status']=='PASSED_SIMULATED_FORMED_BUFFER' and not rep['errors']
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
    checks['loaded_returns'] = repair_checks(d)
    return_feedback(path,rep,checks['loaded_returns'])
    checks['inventory'] = inventory(d)
    checks['weld_ledger'] = weld_occupancy(rep['sequence'])
    checks['forecast_history'] = forecast_history(rows,rep['forecast_updates'],checks)
    checks['vehicle_selection'] = quote_checks(d,checks['faults']['battery']['begin'])
    checks['background'] = workshop(rep)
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
