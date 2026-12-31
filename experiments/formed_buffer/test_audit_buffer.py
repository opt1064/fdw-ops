"""Adversarial synthetic fixtures only. Run with python -B test_audit_buffer.py."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit_buffer as audit


def step(p, group, phase, begin, end, vehicle=None, cycle=1, attempt=1):
    return dict(part_id=p, group=group, phase=phase, begin=begin, end=end,
                cycle=cycle, attempt=attempt, carrier=vehicle)


def example():
    d = dict(sequence=[], dispatches=[], fleet=dict(repair_waypoints_m=deepcopy(audit.ROUTE),
             repair_durations_s=[35.6,4.9],bypass_stock_duration_s=66.8))
    for i in range(4):
        p = f'TUBE_{1+3*i:02d}'
        t,n = 50000*i, 4*i+1
        d['dispatches'].append(dict(part_id=p,kind='repair',attempt=2,carrier='A',tick=t+1000,
                                    age_s=0.,credit_s=60,slot_loss_s=20.,
                                    bids=[dict(load_s=(t+12460)/120),dict(load_s=(t+15000)/120)]))
        d['sequence'].extend([
            step(p,'VISION','RGB_SCAN',t,t+1000,None,n),
            step(p,'SORT','RETRACT_OPEN',t+2000,t+3000,None,n),
            step(p,'RELOAD','WRIST_RESTORE',t+3000,t+4000,'A',n),
            step(p,'RELOAD','AMR_CLEAR',t+9500,t+10000,'A',n),
            step(p,'BACK','BACK_LOADED',t+10000,t+14272,'A',n),
            step(p,'BACK','BACK_LOADED',t+14272,t+14860,'A',n),
            step(p,'LOAD','APPROACH_OPEN',t+14860,t+15300,'A',n+2,2),
            step('OTHER','DELIVER','AMR_CLEAR',t+9800,t+10500,'B',n+1),
            step('OTHER','DELIVER','TRANSPORT',t+12676,t+15000,'B',n+1)])
    return d


class ReturnRoute(unittest.TestCase):
    def test_repair_reservations(self):
        passes = audit.repair_checks(example())
        self.assertEqual(len(passes),4)
        self.assertEqual(passes[0]['crossing_release_s'],22.3)
        self.assertEqual(passes[1]['driving_s'],40.5)

    def test_reject_substitution_and_wrong_release(self):
        for index,k,value in [(4,'carrier','B'),(5,'begin',14271),(6,'cycle',4),
                              (8,'begin',12675),(8,'begin',12677),(8,'carrier','A')]:
            d = example()
            d['sequence'][index][k]=value
            with self.subTest(index=index,k=k,value=value):
                with self.assertRaises(ValueError):
                    audit.repair_checks(d)

    def test_reject_forged_priority(self):
        for field,value in [('attempt',1),('tick',900),('slot_loss_s',0.),('credit_s',70)]:
            d = example()
            d['dispatches'][0][field] = value
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    audit.repair_checks(d)

    def test_reject_unapproved_geometry(self):
        d = example()
        d['fleet']['repair_waypoints_m'][1][1]=4.75
        with self.assertRaises(ValueError):
            audit.repair_checks(d)

    def test_loaded_track(self):
        origin = [24.31,10.1,.85]
        path = []
        a,b,c,e = audit.ROUTE
        diagonal = math.atan2(a[1]-b[1],a[0]-b[0])
        for start,end,count,yaw in [(a,a,420,diagonal),(a,b,2052,diagonal),
                                    (b,b,420,math.pi/2),(b,c,960,math.pi/2),
                                    (c,c,420,0.),(c,e,588,0.)]:
            for i in range(1,count+1):
                xy = [v+(w-v)*i/count-offset for v,w,offset in zip(start,end,origin)]
                path.append(dict(cradle_m=xy+[0.],yaw_rad=yaw))
        stats = audit.track_check(path,origin)
        self.assertEqual(stats['samples'],4860)
        self.assertLess(stats['max_deviation_mm'],1e-6)
        for changed in (path[:-1],path+[path[-1]],list(reversed(path))):
            with self.assertRaises(ValueError):
                audit.track_check(changed,origin)
        path[800]['cradle_m'][1] -= .002
        with self.assertRaisesRegex(ValueError,'outside'):
            audit.track_check(path,origin)


class Buffer(unittest.TestCase):
    def test_release_waits_for_repair(self):
        arcs = [step('TUBE_08','TRACE','WELD',5000,5300),
                step('TUBE_07','TRACE','WELD',20000,20300,attempt=2)]
        seen = {('TUBE_01',1):(500,'REWORK'), ('TUBE_04',1):(3000,'REWORK'),
                ('TUBE_07',1):(6700,'REWORK'), ('TUBE_10',1):(30000,'REWORK')}
        self.assertEqual(audit.release_clock(arcs,seen,9,0),(20000,'repair_arc',[1,4]))
        seen['TUBE_07',1]=(6700,'PASS')
        self.assertEqual(audit.release_clock(arcs,seen,9,0),(6701,'negative_scan',[1,4]))
        del seen['TUBE_04',1]
        self.assertEqual(audit.release_clock(arcs,seen,9,0),(5000,'fresh_arc',[1]))

    def test_never_wait_for_future_without_history(self):
        arcs = [step('TUBE_05','TRACE','WELD',5000,5300)]
        seen = {('TUBE_01',1):(500,'REWORK'), ('TUBE_04',1):(5100,'REWORK')}
        self.assertEqual(audit.release_clock(arcs,seen,6,0),(5000,'fresh_arc',[1]))

    def test_delayed_first_and_machine_restart(self):
        arcs = [step('TUBE_01','TRACE','WELD',9000,9500),
                step('TUBE_09','TRACE','WELD',15000,15500)]
        self.assertEqual(audit.release_clock(arcs,{},2,0)[0],18768)
        self.assertEqual(audit.release_clock(arcs,{},10,20000)[0],20000)

    def test_wip_exits_only_after_terminal_sort(self):
        d = dict(n=2,begin=-3312,end=6000,forming=[
            dict(part_id='A',begin=-3312,end=0),dict(part_id='B',begin=600,end=3912)],
            sequence=[step('A','SUPPLY','INFEED_SETTLE',0,120),
                      step('A','SORT','RETRACT_OPEN',400,500),
                      step('B','SUPPLY','INFEED_SETTLE',4152,4272),
                      step('B','SORT','RETRACT_OPEN',4900,5000),
                      step('A','SORT','RETRACT_OPEN',5900,6000,attempt=2)])
        got = audit.inventory(d)
        self.assertEqual(got['peak_wip'],2)
        self.assertEqual(got['mean_wip'],(9312+4400)/9312)
        self.assertEqual(got['fork_wait_s'],2)
        d['sequence'].pop()
        with self.assertRaises(ValueError):
            audit.inventory(d)


if __name__ == '__main__':
    unittest.main()
