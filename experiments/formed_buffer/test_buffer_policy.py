"""CPU-only checks of the production release, assignment and return rules.

Run python -B test_buffer_policy.py. All inputs are synthetic. No controller,
plant, recording, simulator, or network connection is needed.
"""
from itertools import pairwise
import math
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import buffered as policy


def phase(n, tick, attempt=1, name='WELD'):
    return dict(part_id=f'TUBE_{n:02d}', attempt=attempt, phase=name, begin=tick)


def scan(n, tick, verdict='REWORK', attempt=1):
    return dict(part_id=f'TUBE_{n:02d}', attempt=attempt, tick=tick,
                decision=dict(verdict=verdict))


class Release(unittest.TestCase):
    def test_first_two_blanks_and_settling_margin(self):
        self.assertEqual(policy.roll_window([], 1, {}, []), -3312)
        self.assertEqual(policy.BUFFER, 240)
        for arc in (14916, 18768, 18769):
            start = policy.roll_window([phase(1, arc)], 2, {}, [])
            self.assertEqual(start, max(18768, arc))
            self.assertGreaterEqual(start + policy.ROLL + policy.BUFFER, 186 * 120)

    def test_future_and_same_tick_scans_do_not_train_forecast(self):
        # With just one earlier observation, there is no interval to extrapolate.
        for tick in (5000, 5001, 10000):
            orders = [scan(1, 500), scan(4, tick)]
            self.assertEqual(policy.roll_window([phase(8, 5000)], 9, {}, orders), 5000)

    def test_missing_predicted_first_scan_cannot_be_replaced_by_retry(self):
        for extra in ([], [scan(7, 5200, 'PASS', 2)], [scan(8, 5500, 'PASS')]):
            with self.assertRaises(policy.runtime12.WaitingForCamera):
                policy.roll_window([phase(8, 5000)], 9, {},
                                   [scan(1, 500), scan(4, 4999)] + extra)

    def test_wrong_prediction_releases_one_tick_after_first_scan(self):
        for outcome in ('PASS', 'FAIL'):
            for tick in (5000, 5001, 7000):
                orders = [scan(1, 500), scan(4, 1200), scan(7, tick, outcome)]
                self.assertEqual(policy.roll_window([phase(8, 5000)], 9, {}, orders), tick + 1)

    def test_confirmed_repair_uses_retry_arc_even_if_orders_are_shuffled(self):
        seq = [phase(7, 2500), phase(8, 5000), phase(7, 8200, 2)]
        orders = [scan(4, 4900), scan(7, 5300), scan(1, 650), scan(5, 4120, attempt=2)]
        for records in (orders, orders[::-1]):
            self.assertEqual(policy.roll_window(seq, 9, {}, records), 8200)

    def test_irregular_spacing_and_round_to_even(self):
        # (6 - 1) / 2 == 2.5 rounds to 2. Predict ordinal 8, delaying blank 10.
        seq = [phase(9, 5000), phase(8, 9200, 2), phase(10, 5100)]
        orders = [scan(1, 300), scan(6, 3800), scan(3, 1500), scan(8, 5900)]
        self.assertEqual(policy.roll_window(seq, 10, {}, orders), 9200)
        self.assertEqual(policy.roll_window(seq, 11, {}, orders), 5100)

    def test_machine_fence_and_retry_whichever_is_later(self):
        seq = [phase(9, 5000), phase(8, 9200, 2), phase(7, 4800, 2, 'RGB_SCAN')]
        orders = [scan(1, 300), scan(6, 3800), scan(3, 1500), scan(8, 5900)]
        for outage in (4399, 4400, 4401):
            self.assertEqual(policy.roll_window(seq, 10, dict(machine=outage), orders),
                             max(9200, 4800 + outage))


def first_decision(verdict='REWORK', reload_ticks=6780, bypass_ticks=None):
    """Give the real planner one completed scan. Stop at its next camera request.

    Compress each service into one synthetic phase. Vary the pickup and bypass
    lengths solely to exercise thresholds that the fixed study lot misses.
    """
    phases = [
        ('SUPPLY','INFEED_SETTLE',5196), ('LOAD','APPROACH_OPEN',4740),
        ('COUPLE','CLAMP_CLOSE',3360), ('TRACE','WELD',4500),
        ('RETURN','LEAVE_SEAM',3960), ('RELEASE','UNCLAMP',360),
        ('DELIVER','PICK_APPROACH',4200), ('DELIVER','TRANSPORT',3984),
        ('DELIVER','UNLOAD_APPROACH',4560), ('CLEAR','WRIST_RESET',2160),
        ('VISION','RGB_SCAN',3600), ('SORT','RETRACT_OPEN',3480),
        ('RESET','EMPTY_TO_DOCK',5040), ('RELOAD','WRIST_RESTORE',reload_ticks),
        ('INDEX','INDEX_BANK',600), ('BACK','ENTER_STOCK',2268),
        ('BACK','BACK_STOCK',3396), ('BACK','BACK_EMPTY',3984)]
    ref = dict(sequence=[dict(group=g, phase=p, begin=0, end=dt, cycle=2 if g=='INDEX' else 1)
                         for g,p,dt in phases])
    passed = verdict=='PASS'
    observed = {('TUBE_01',1): dict(part_id='TUBE_01',attempt=1,valid=True,
                 pipe_path='/World/TUBE_01',verdict=verdict,release_eligible=passed,
                 score=1. if passed else .78,rack='SHIPPING' if passed else 'REWELD')}
    plan = policy.Planner(ref, True, {}, observed, True)
    if bypass_ticks is not None:
        plan.blocks['BYPASS'] = [('BACK','BYPASS_STOCK',bypass_ticks)]
    try:
        plan.schedule()
    except policy.runtime12.WaitingForCamera:
        if len(plan.orders)!=1:
            raise AssertionError('planner did not consume the first scan')
        return plan
    raise AssertionError('planner went past missing second scan')


class AssignmentAndReturn(unittest.TestCase):
    def test_credit_equality_grants_repair_and_one_tick_over_defers(self):
        for dt in (8243,8244,8245):
            plan = first_decision(reload_ticks=dt)
            choice, = [r for r in plan.dispatches if 'bids' in r]
            if dt <= 8244:
                self.assertEqual((choice['kind'],choice['attempt']), ('repair',2))
                self.assertEqual(choice['slot_loss_s'],round(60+(dt-8244)/120,3))
                self.assertEqual(choice['credit_s'],60)
            else:
                self.assertEqual((choice['kind'],choice['deferred']), ('raw','TUBE_01'))

    def test_work_balance_breaks_tie_but_never_delays_berth(self):
        for dt,vehicle in ((4187,'A'),(4188,'A'),(4189,'B')):
            plan = first_decision('PASS',bypass_ticks=dt)
            choice, = [r for r in plan.dispatches if 'bids' in r]
            self.assertEqual(choice['carrier'],vehicle)
            offers = {b['carrier']:b for b in choice['bids']}
            self.assertLess(offers['A']['imbalance'],offers['B']['imbalance'])
            self.assertEqual(offers['A']['load_s']==offers['B']['load_s'],dt==4188)

    def test_crossing_clearance_and_robot_departure_boundary(self):
        for dt in (1859,1860,1861,6780):
            plan = first_decision(reload_ticks=dt)
            self.assertEqual((plan.length('BAY'),plan.length('ENTER'),plan.cross),
                             (4272,588,2676))
            first,second = [s for s in plan.seq if s['phase']=='BACK_LOADED']
            self.assertEqual(first['end'],second['begin'])
            departure = policy.phase(plan.seq,'TUBE_02','TRANSPORT')
            self.assertNotEqual(first['carrier'],departure['carrier'])
            self.assertEqual(departure['begin'],max(48636,first['begin']+2676))
            self.assertEqual(departure['begin']-48636,max(0,dt-1860))

    def test_direct_return_respects_turn_and_drive_limits(self):
        bay,approach = policy.auto_fleet.repair_routes()
        legs = bay+approach
        self.assertEqual([leg.duration for leg in legs],[3.5,17.1,3.5,8.,3.5,4.9])
        self.assertEqual(legs[1].end[:2],(20.9,4.83))
        for a,b in pairwise(legs):
            self.assertEqual(a.end,b.start)
        for leg in legs:
            n = round(120*leg.duration)
            poses = [leg.sample(i/120) for i in range(n+1)]
            self.assertEqual((poses[0],poses[-1]),(leg.start,leg.end))
            speed = [120*math.dist(a[:2],b[:2]) for a,b in pairwise(poses)]
            yaw = [120*abs(a[2]-b[2]) for a,b in pairwise(poses)]
            self.assertFalse(max(speed)>0 and max(yaw)>0)
            for values,vmax,amax in ((speed,.93,.44),(yaw,.78,.63)):
                self.assertLessEqual(max(values),vmax+1e-8)
                self.assertLessEqual(max(120*abs(b-a) for a,b in pairwise(values)),amax+1e-8)


if __name__=='__main__':
    unittest.main()
