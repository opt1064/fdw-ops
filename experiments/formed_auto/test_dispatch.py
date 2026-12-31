"""Independent checks for the 120 Hz three-sheet reference and its schedules.

Set FDW_FORMED_REFERENCE to the archived formed_line_*.json or a reduced
scheduling input exported from that report. No Isaac or network calls.
"""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dispatch
import runtime12

sys.path.insert(0, str(HERE.parent/'formed_parallel'/'code'))
import handoffs

SAMPLES = 240
STOCK, BERTH = (13.05, 4.90), (16.50, 8.10)
WELD, INSPECT = (23.23, 10.10), (34.60, 4.40)
NORTH, CORNER, BAY = (13.05, 10.1), (23.23, 4.75), (20.9, 10.1)
# Draw the XY routes directly from the workshop dimensions and route timings.
# Repeated positions are in-place turns or staging waits. Durations in seconds.
FEED = [(3.5, STOCK), (8., NORTH), (3.5, NORTH)]
RETURN = [(3.5, INSPECT), (14.6, CORNER)]
TO_BAY = RETURN + [(2.9, CORNER), (4.9, (20.9, 4.75)), (3.5, (20.9, 4.75)), (8.1, BAY), (3.5, BAY)]
PATHS = {
    'ENTER_STOCK': (BERTH, [(6.1, (13.05, 8.10)), (3.5, (13.05, 8.10)), (5.8, STOCK), (3.5, STOCK)]),
    'SUPPLY_TRANSPORT': (STOCK, FEED + [(13.3, WELD)]),
    'STAGED': (STOCK, FEED + [(10.8, BAY), (26.5, BAY), (4.9, WELD)]),
    'BACK_STOCK': (WELD, [(13.3, NORTH), (3.5, NORTH), (8., STOCK), (3.5, STOCK)]),
    'TRANSPORT': (WELD, [(3.5, WELD), (8.1, CORNER), (3.5, CORNER), (14.6, INSPECT), (3.5, INSPECT)]),
    'BACK_EMPTY': (INSPECT, RETURN + [(3.5, CORNER), (8.1, WELD), (3.5, WELD)]),
    'BYPASS_STOCK': (INSPECT, TO_BAY + [(10.8, NORTH), (3.5, NORTH), (8., STOCK), (3.5, STOCK)]),
    'RETURN_LOADED': (INSPECT, TO_BAY),
    'DOCK_LOADED': (BAY, [(4.9, WELD)]),
}


def advance(start, end, duration):
    """Sample each translation independently with symmetric acceleration."""
    t = np.arange(round(duration*SAMPLES))/SAMPLES
    if start == end:
        return np.broadcast_to(start, (len(t), 2))
    v, a, j = .93, .44, .2
    ramp = v/a+j
    if duration < 2*ramp or math.dist(start, end)/(duration-ramp) > v:
        raise AssertionError('infeasible cruise speed')
    u = np.minimum(t, duration-t)
    # Piecewise integral of jerk-limited speed. Mirror about the midpoint.
    x = np.where(u < j, u**3/(6*j*(ramp-j)),
                 np.where(u < ramp-j, (u*(u-j)/2+j*j/6)/(ramp-j),
                          u-ramp/2+np.maximum(ramp-u, 0)**3/(6*j*(ramp-j))))
    progress = np.where(t < duration/2, x/(duration-ramp), 1-x/(duration-ramp))
    return np.asarray(start) + progress[:, None] * np.subtract(end, start)


def independent_minimum(plan):
    """Check both moving and parked vehicles, including every loaded wait."""
    batch = plan['policy'] == 'batch'
    closest = math.inf
    for b in range((plan['n']+2)//3 if batch else 1):
        rows = [s for s in plan['sequence'] if not batch or (s['cycle']-1)//4 == b]
        origin = b*143400
        tracks = []
        for vehicle, pose in [('A', STOCK), ('B', BERTH)]:
            trace = np.empty(((max(s['end'] for s in rows)-origin)*2+1, 2))
            cursor = 0
            for s in rows:
                if s['carrier'] != vehicle:
                    continue
                i, k = (s['begin']-origin)*2, (s['end']-origin)*2
                if not cursor <= i < k:
                    raise AssertionError('double assignment')
                trace[cursor:i] = pose
                phase = s['phase']
                if phase == 'BACK_LOADED':
                    phase = 'BACK_EMPTY' if batch else 'RETURN_LOADED' if pose == INSPECT else 'DOCK_LOADED'
                if phase == 'SUPPLY_TRANSPORT' and batch and s['cycle'] % 4 == 3:
                    phase = 'STAGED'
                if phase in PATHS:
                    start, route = PATHS[phase]
                    if start != pose:
                        raise AssertionError('wrong departure')
                    for seconds, target in route:
                        steps = round(seconds*SAMPLES)
                        trace[i:i+steps] = advance(pose, target, seconds)
                        i += steps
                        pose = target
                    if i != k:
                        raise AssertionError('travel duration changed')
                else:
                    dock = (STOCK if phase.startswith('INFEED_') else INSPECT if s['group']=='RELOAD'
                            or phase.startswith(('UNLOAD_', 'INSPECT_', 'TO_INSPECTION')) else WELD)
                    if pose != dock:
                        raise AssertionError('wrong handover dock')
                    trace[i:k] = pose
                cursor = k
            trace[cursor:] = pose
            tracks.append(trace)
        relative = tracks[0]-tracks[1]
        closest = min(closest, float(np.hypot(relative[:,0], relative[:,1]).min()))
    return closest


def reference_path():
    if path := os.getenv('FDW_FORMED_REFERENCE'):
        return Path(path)
    for root in HERE.parents:
        path = root/'FDW-Flow'/'raw'/'formed_line_20261230_233251_138443ae.json'
        if path.is_file():
            return path
    raise FileNotFoundError('Set FDW_FORMED_REFERENCE to the 3-plate report')


class TestDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = reference_path()
        cls.ref = json.loads(cls.path.read_bytes())
        cls.plans = {p:dispatch.build(cls.ref, 12, p) for p in ('batch', 'dynamic', 'no_credit')}

    def test_frozen_plan(self):
        a = self.plans['dynamic']
        self.assertEqual(hashlib.sha256(json.dumps(a['sequence'], sort_keys=True).encode()).hexdigest(),
                         'e59e3aa6ce4b62b762978ba9ff854e90038eb70b7fd7de3b6de6be2092aa4fe3')
        self.assertEqual((a['begin'], a['end']), (-3312, 406236))
        batch = self.plans['batch']
        self.assertEqual(batch['sequence'][:len(self.ref['sequence'])], self.ref['sequence'])
        self.assertEqual(batch['end']-batch['begin'], 4*143400)
        self.assertEqual([s['end']-s['begin'] for s in batch['staging']], [3180]*4)
        for plan in self.plans.values():
            json.dumps(plan, allow_nan=False)
            self.assertEqual(len(plan['dispatches']), 32)
            self.assertCountEqual([q['decision']['verdict'] for q in plan['orders']],
                                  ['REWORK','PASS','FAIL','PASS']*4)

    def test_whole_range(self):
        for n in range(10,21):
            for policy in self.plans:
                with self.subTest(n=n, policy=policy):
                    plan = dispatch.build(self.ref, n, policy)
                    self.assertEqual(len(plan['orders']), n+(n+2)//3)
                    self.assertEqual(len(plan['forming']), n)
                    last_retract = -3312
                    for j, roll in enumerate(plan['forming']):
                        phases = {s['phase']:s for s in plan['sequence'] if s['part_id'] == roll['part_id']}
                        self.assertEqual(roll['end']-roll['begin'], 3312)
                        self.assertLessEqual(last_retract, roll['begin'])
                        self.assertLessEqual(roll['end'], phases['INFEED_SETTLE']['begin'])
                        if j and (policy != 'batch' or j%3):
                            move = phases['INDEX_BANK']
                            self.assertEqual(move['end']-move['begin'], 600)
                            self.assertLessEqual(last_retract, move['begin'])
                            self.assertLessEqual(move['end'], roll['begin'])
                        last_retract = phases['INFEED_RETRACT']['end']
        for n in (9,21,12.,True):
            with self.assertRaises(ValueError):
                dispatch.build(self.ref,n)

    def test_distance(self):
        survey = self.ref['survey']
        required = 2*survey['radius']+survey['clearance']
        partial = [dispatch.build(self.ref, n, 'batch') for n in (10,11)]
        for plan in [*self.plans.values(), *partial]:
            closest = independent_minimum(plan)
            self.assertAlmostEqual(closest, plan['fleet']['min_center_distance_m'], places=6)
            # Relative speed <= 1.86 m/s and <= half a sampling interval from
            # the nearest sample for every instant, including turns and waits.
            self.assertGreater(closest-.93/SAMPLES, required)

    def test_crossing_without_wait(self):
        plan = deepcopy(self.plans['dynamic'])
        rows = plan['sequence']
        arrival, = [s for s in rows if s['cycle']==2 and s['phase']=='TRANSPORT']
        clear, = [s for s in rows if s['cycle']==2 and s['phase']=='AMR_CLEAR']
        self.assertEqual(arrival['begin']-clear['end'], 5232)
        dt = arrival['end']-arrival['begin']
        arrival.update(begin=clear['end'], end=clear['end']+dt)
        self.assertLess(independent_minimum(plan), .001)
        with self.assertRaisesRegex(ValueError, 'AMRs too close'):
            dispatch.auto_fleet.audit(rows, self.ref)

    def test_controller_live(self):
        # Simulate the same event order as line.py: observe after a completed
        # RGB scan, then authorize dispatches before the next physics tick.
        nominal = self.plans['dynamic']
        records = []
        class Journal:
            def event(self, name, **fields):
                records.append((name, fields))
        ctl = runtime12.Controller(self.ref, nominal, {})
        self.assertEqual(set(ctl.ref), {'sequence'})
        scans = {s['tick']:s['decision'] for s in nominal['orders']}
        with redirect_stdout(io.StringIO()):
            for tick in sorted(set(scans) | set(ctl.by_tick)):
                if tick in scans:
                    ctl.observe(scans[tick], scans[tick]['gap_mm'], tick)
                ctl.authorize(tick, Journal())
        self.assertEqual(ctl.issued, nominal['dispatches'])
        self.assertEqual(len(records), 32)
        for name, row in records:
            self.assertEqual(name,'DISPATCH')
            self.assertEqual(row['observed_count'], sum(k<=row['tick'] for k in scans))
            self.assertEqual(row['dispatch']['tick'], row['tick'])
        first, second = sorted(scans)[:2]
        for stale, tick in [(scans[second],first), (scans[first], first-1), (scans[first], first+1)]:
            pending = runtime12.Controller(self.ref, nominal, {})
            with self.assertRaises(ValueError):
                pending.observe(stale, stale['gap_mm'], tick)
            with self.assertRaises(ValueError):
                pending.authorize(first, Journal())
        pending = runtime12.Controller(self.ref, nominal, {})
        pending.observe(scans[first], scans[first]['gap_mm'], first)
        with self.assertRaises(ValueError):
            pending.observe(scans[first], scans[first]['gap_mm'], first)

    def test_runtime_carrier_and_guard_frames(self):
        # Test software frame conventions and contact routing with synthetic
        # input. This neither predicts nor validates actual contact forces.
        plan = self.plans['dynamic']
        seq = runtime12.physical(plan)
        fleet = runtime12.Fleet(self.ref['survey'], seq)
        self.assertAlmostEqual(independent_minimum(dict(plan, sequence=seq)), 2., places=6)
        returns = [s for s in seq if s['phase']=='BACK_LOADED']
        self.assertEqual(len(returns),8)
        for leave, enter in zip(returns[::2],returns[1::2]):
            self.assertEqual(leave['end'], enter['begin'])
            self.assertEqual((leave['part_id'],leave['carrier']), (enter['part_id'],enter['carrier']))
            route = fleet.tracks[leave['carrier']]
            np.testing.assert_allclose(route[[leave['begin'],leave['end'],enter['end']]],
                                       [(*INSPECT, math.pi/2),(*BAY,0.),(*WELD,0.)])
            reload, = [s for s in seq if s['part_id']==leave['part_id'] and s['attempt']==2
                       and s['group']=='LOAD' and s['phase']=='APPROACH_OPEN']
            self.assertEqual((enter['end'],enter['carrier']), (reload['begin'],reload['carrier']))
        held = [s for s in seq if 'motion_end' in s]
        self.assertEqual(len(held),4)
        for wait in held:
            self.assertEqual((wait['group'],wait['phase']), ('DELIVER','AMR_CLEAR'))
            self.assertEqual(wait['motion_end']-wait['begin'], 360)
            self.assertEqual(wait['end']-wait['motion_end'], 5232)
            poses = fleet.tracks[wait['carrier']][wait['begin']:wait['end']+1]
            self.assertTrue(np.all(poses == (*WELD,0.)))
            out, = [s for s in seq if s['cycle']==wait['cycle'] and s['phase']=='TRANSPORT']
            self.assertEqual(out['begin'], wait['end'])
        keys = set()
        for s in seq:
            if handoffs.condition(s) is None:
                continue
            guard = handoffs.Barrier(s, 'LIVE', True)
            self.assertNotIn(guard.key,keys)
            keys.add(guard.key)
            if handoffs.condition(s) != 'cradle':
                continue
            right = s['carrier']=='B'
            for t in range(-30,1):
                x, y, angle = fleet.tracks[s['carrier']][s['end']+t]
                pose = [x-self.ref['stage_origin_m'][0], y-self.ref['stage_origin_m'][1],
                        self.ref['mobile_seat_m'][2], angle]
                slots = self.ref['outputs']
                forces = [0.]*(24+4*len(slots))
                idx = len(forces)-4 if right else 4
                forces[idx:idx+4] = [10.]*4
                channels = handoffs.hold_channels(s, forces, slots, pose, None)
                row = dict(center_m=pose[:3], axis=[-math.sin(angle), math.cos(angle),0.],
                           pads_n=[0.,0.], **channels)
                packet = guard.sample(t,row,{},s['end']+t,[],[],[],[],False)
                self.assertEqual(packet['truth']['front'],20.)
                self.assertEqual(packet['truth']['rear'],20.)
            self.assertEqual(packet['state'],'GO')
            self.assertEqual(packet['proof'],0)
            forces[4 if right else -4] = 1.
            with self.assertRaisesRegex(ValueError,'foreign contact'):
                handoffs.hold_channels(s, forces, slots, pose, None)
        self.assertEqual(len(keys),184)

    def test_delivery_and_reload_evidence(self):
        """Optional raw replay, with an explicitly synthetic station dwell challenge."""
        from formed_delivery import InspectionEvidence
        from fdw_sim.visualization.multi_motion import RACKS, ReturnAudit
        from fdw_sim.visualization.multi_line import back_loaded

        directory = self.path.with_suffix('.ticks')
        if not directory.is_dir():
            self.skipTest('optional full 3-sheet tick archive unavailable')

        def measurements(i):
            with gzip.open(directory/f'{i:04d}.jsonl.gz') as stream:
                yield from map(json.loads, stream)

        ref = self.ref
        mass, seat = ref['mass_kg'], ref['mobile_seat_m']
        reload = ReturnAudit(1/120., ref['station']['base_m'], seat)
        reload.evidence = InspectionEvidence(1/120., RACKS['REWELD'], seat, mass)
        drift = []
        source = ref['cycles'][1]['delivery']
        loaded = []
        for i,s in enumerate(ref['sequence']):
            if s['cycle']==2 and s['group']=='DELIVER':
                loaded.append((s['phase'],list(measurements(i))))
            if s['cycle']==1 and s['group']=='RELOAD':
                reload.before(s['phase'])
                for record in measurements(i):
                    reload.update(record)
            if s['phase']=='BACK_LOADED':
                drift.extend(map(back_loaded, measurements(i)))
        self.assertEqual(reload.finish()['status'],'PASSED_SIMULATED_REWORK_RELOAD')
        self.assertLess(max(drift),.005)

        def extended(fail):
            checker = InspectionEvidence(1/120., source['source_m'], source['target_m'], mass)
            shift = 0
            for phase, records in loaded:
                if phase=='TRANSPORT':
                    checker.require_departure()
                for row in records:
                    checker.update(dict(row,time_s=row['time_s']+shift/120.))
                if phase=='AMR_CLEAR':
                    # Repeat the last measured pose at rest for the crossing
                    # hold. Test both a steady signal and a missing rear load.
                    shift = 5232
                    for j in range(1,shift+1):
                        last = dict(records[-1],time_s=records[-1]['time_s']+j/120.)
                        if fail and 1300<j<1320:
                            last['cradle_n']=[8.,8.,0.,0.]
                        checker.update(last)
            return checker.result()
        self.assertEqual(extended(False)['status'],'PASSED_SIMULATED_INSPECTION_TRANSFER')
        with self.assertRaisesRegex(ValueError,'transport blocked:.*min_rear_n'):
            extended(True)

    def test_observed_replay(self):
        actions = self.plans['dynamic']['orders']
        observations = {(e['part_id'],e['attempt']):dict(e['decision'], measured=True)
                        for e in reversed(actions)}
        for policy in self.plans:
            replay = dispatch.build(self.ref, policy=policy, observed=observations)
            self.assertEqual(replay['sequence'], self.plans[policy]['sequence'])
            self.assertEqual(replay['dispatches'], self.plans[policy]['dispatches'])
            self.assertTrue(all(r['source']=='observed' and r['decision']['measured'] for r in replay['orders']))

    def test_future_decisions_cannot_change_earlier_actions(self):
        nominal = self.plans['dynamic']
        for first in [r for r in nominal['orders'] if r['decision']['verdict']=='REWORK']:
            part, tick = first['part_id'], first['tick']
            other = dict(self.ref['cycles'][1]['decision'], part_id=part, pipe_path='/World/'+part)
            changed = dispatch.build(self.ref, observed={(part,1):other})
            # Cycle is an offline ordinal. The next sheet is indexed even
            # before the controller knows its future position in the weld queue.
            def prefix(plan):
                return [[{k:v for k,v in r.items() if k!='cycle'} for r in plan[group]
                         if r.get('begin', r.get('tick')) < tick]
                        for group in ('sequence','orders','dispatches','forming')]
            self.assertEqual(prefix(nominal), prefix(changed))
            self.assertEqual(len(changed['orders']), 15)
            self.assertFalse(any(d['part_id']==part and d['attempt']==2 for d in changed['dispatches']))
            with self.assertRaisesRegex(ValueError, 'different batch repair path'):
                dispatch.build(self.ref, policy='batch', observed={(part,1):other})

    def test_reject_wrong_receipts(self):
        order = self.plans['dynamic']['orders'][0]
        d = order['decision']
        for edits in [dict(attempt=2),dict(valid=False),dict(part_id='TUBE_10'),dict(pipe_path='/World/TUBE_03'),
                      dict(verdict='PASS'),dict(rack='SHIPPING'),dict(score=float('nan')),dict(release_eligible=True)]:
            with self.assertRaises(ValueError):
                dispatch.build(self.ref, observed={('TUBE_01',1):dict(d, **edits)})
        with self.assertRaisesRegex(ValueError,'unexpected inspection key'):
            dispatch.build(self.ref, observed={('TUBE_30',1):d})

    def test_decisions_and_priority(self):
        for policy, credit in [('dynamic',60), ('no_credit',0)]:
            plan = self.plans[policy]
            scans = {(s['part_id'],s['attempt']):s['end'] for s in plan['sequence'] if s['group']=='VISION'}
            for d in plan['dispatches']:
                if 'bids' not in d:
                    continue
                self.assertEqual({b['carrier'] for b in d['bids']}, {'A','B'})
                self.assertIn(d['tick'], scans.values())
                if d['kind']=='repair':
                    self.assertGreaterEqual(d['tick'], scans[d['part_id'],1])
                    self.assertEqual(d['age_s']+credit, d['credit_s'])
                    self.assertLessEqual(d['slot_loss_s'], d['credit_s'])
                else:
                    best = min(d['bids'], key=lambda q:(q['cost_s'],q['load_s']))
                    self.assertEqual(d['carrier'], best['carrier'])
            deferred = [d['deferred'] for d in plan['dispatches'] if d.get('deferred')]
            self.assertEqual(deferred, [] if credit else ['TUBE_01','TUBE_04','TUBE_07','TUBE_10'])


if __name__ == '__main__':
    unittest.main()
