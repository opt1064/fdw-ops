"""Longitudinal three-sheet reference replayed on a finite lot.

The reference contributes service times and measured camera profiles.  Forecast
dispatches are not robot permissions.  Before each physical action check the
live attempt order and the phase gate. All intervals are in 120 Hz ticks.
"""
from copy import deepcopy

from fdw_sim.visualization import auto_line, auto_fleet, auto_metrics

HZ = 120
ROLL = 3312
BATCH = 143400
CREDIT = 60
BALANCE = 15


def _decision(ref, number, attempt, observed):
    part = f'TUBE_{number:02d}'
    key = part, attempt
    if key in observed:
        d = deepcopy(observed[key])
        source = 'observed'
    else:
        profile = ref['cycles'][3 if attempt == 2 else (number - 1) % 3]
        scan = profile['scan']
        if scan['valid'] is not True or scan['attempt'] != attempt or scan['part_id'] != profile['part_id']:
            raise ValueError('invalid source inspection identity')
        d = deepcopy(profile['decision'])
        if (d['part_id'], d['attempt'], d['pipe_path']) != (scan['part_id'], attempt, '/World/'+scan['part_id']):
            raise ValueError('source decision does not match scan')
        d.update(part_id=part, pipe_path='/World/'+part)
        for q in d.get('quarantine_events', ()):
            q.update(part_id=part, job_id='SCAN_'+part)
        d['gap_mm'] = scan['gap_mm']
        source = 'reference'
    score = d['score']
    verdict = 'PASS' if score >= .85 else 'REWORK' if score >= .65 else 'FAIL'
    if (not 0 <= score <= 1 or d['part_id'] != part or d['attempt'] != attempt
            or d['valid'] is not True or d['verdict'] != verdict
            or d['pipe_path'] != '/World/'+part or d['release_eligible'] != (verdict == 'PASS')
            or d['rack'] != {'PASS': 'SHIPPING', 'REWORK': 'REWELD', 'FAIL': 'REJECT'}[verdict]):
        raise ValueError('inspection mismatch')
    return d, source


class Continuous(auto_line.Line):
    def __init__(self, ref, n, policy, observed):
        super().__init__(ref, n, policy)
        self.observed = observed

    def observe(self, job):
        decision, source = _decision(self.ref, job.number, job.attempt, self.observed)
        if decision['verdict'] == 'REWORK':
            if self.repair or job.attempt != 1:
                raise ValueError('occupied repair slot or repeated repair')
            self.repair = job
        self.orders.append(dict(part_id=job.part, attempt=job.attempt, tick=job.scan, decision=decision, source=source))


def _dynamic(ref, n, observed, policy):
    line = Continuous(ref, n, policy, observed)
    seq, orders, dispatches = line.schedule()
    # The shared former runs one plate ahead whenever the previous fresh tube
    # is on the welding jig. No dependence on its future scan. The next tube
    # can remain on its fork if the weld berth is awarded to a repair.
    forming = [dict(part_id='TUBE_01', begin=-ROLL, end=0)]
    fresh = [s for s in seq if s['phase'] == 'WELD' and s['attempt'] == 1]
    for i, weld in enumerate(fresh[:-1], 2):
        part = f'TUBE_{i:02d}'
        start = weld['begin'] - (396 if i == 2 else 336)
        index, = [s for s in seq if s['part_id'] == part and s['group'] == 'INDEX']
        index.update(begin=start-960 if i == 2 else start-1248, end=start-360 if i == 2 else start-648)
        forming.append(dict(part_id=part, begin=start, end=start+ROLL))
    seq.sort(key=lambda s: s['begin'])
    fleet = auto_fleet.audit(seq, ref)
    return dict(sequence=seq, orders=orders, dispatches=dispatches, fleet=fleet, forming=forming, staging=[])


def _batch(ref, n, observed):
    """Replay the 3-part reference, truncating only unused slots in the last batch."""
    staging_start, staging_end = (round(HZ*t) for t in ref['fleet_plan']['staging_window_s'])
    seq, orders, dispatches, forming, staging = [], [], [], [], []
    for b in range((n+2)//3):
        k = min(3, n-3*b)
        offset = BATCH*b
        for i, run in enumerate(ref['forming']['runs'][:k], 1):
            forming.append(dict(part_id=f'TUBE_{3*b+i:02d}', begin=offset+run['begin'], end=offset+run['end']))
        if k == 3:
            staging.append(dict(part_id=f'TUBE_{3*b+3:02d}', begin=offset+staging_start, end=offset+staging_end))
        for s in auto_metrics._tail(ref['sequence'], k):
            number = 3*b+int(s['part_id'].split('_')[-1])
            part = f'TUBE_{number:02d}'
            first = offset+s['begin']
            end = offset+s['end']
            cycle = k+1 if s['attempt'] == 2 else s['cycle']
            seq.append(dict(s, part_id=part, cycle=cycle+4*b, begin=first, end=end))
            if s['group'] == 'VISION':
                decision, source = _decision(ref, number, s['attempt'], observed)
                if (decision['verdict'] == 'REWORK') != (s['cycle'] == 1):
                    raise ValueError('inspection requires a different batch repair path')
                orders.append(dict(part_id=part, attempt=s['attempt'], tick=end, decision=decision, source=source))
            kind = {('SUPPLY','INFEED_SETTLE'):'raw', ('DELIVER','PICK_APPROACH'):'delivery',
                    ('RELOAD','WRIST_RESTORE'):'repair'}.get((s['group'],s['phase']))
            if kind:
                dispatches.append(dict(part_id=part, attempt=2 if kind=='repair' else s['attempt'],
                                       kind=kind, tick=first, carrier=s['carrier'], reason='기존 3장 배치 고정 배차'))
    return dict(sequence=seq, orders=orders, dispatches=dispatches, forming=forming, staging=staging,
                fleet=dict(ref['fleet'], status='REPEATED_SOURCE_FLEET', zero_reset_assumed=True))


def build(ref, n=12, policy='dynamic', observed=None):
    if type(n) is not int or not 10 <= n <= 20:
        raise ValueError('expected 10 to 20 plates')
    if (ref['status'] != 'PASSED_SIMULATED_FORMED_PARALLEL' or ref['errors']
            or ref['dt_sec'] != 1/HZ or len(ref['cycles']) != 4 or ref['revalidation']['held']):
        raise ValueError('expected verified formed reference')
    if policy == 'batch':
        result = _batch(ref, n, observed or {})
    elif policy in ('dynamic', 'no_credit'):
        credit = CREDIT if policy == 'dynamic' else 0
        result = _dynamic(ref, n, observed or {}, auto_line.Policy(credit, BALANCE))
    else:
        raise ValueError('unknown policy')
    if set(observed or {}) - {(d['part_id'], d['attempt']) for d in result['orders']}:
        raise ValueError('unexpected inspection key')
    seq = result['sequence']
    for m in result['forming']:
        load, = [s for s in seq if s['part_id'] == m['part_id'] and s['phase']=='INFEED_SETTLE']
        if m['end'] > load['begin'] or m['end']-m['begin'] != ROLL:
            raise ValueError('stock requested before forming')
    auto_line.check_flow(seq, result['orders'], result['dispatches'], n)
    result.update(policy=policy, n=n, hz=HZ, begin=-ROLL, end=max(s['end'] for s in seq))
    return result
