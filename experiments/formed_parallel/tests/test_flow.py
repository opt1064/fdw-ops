"""Parallel challenge configuration, inactive blanks, and one-time release."""
import json, math, unittest
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'code'))
import flow
from fdw_sim.visualization import parallel_fleet, parallel_line
from fdw_sim.visualization.inspection_route import InspectionRoute

class Body:
    def __init__(self):
        self.disabled=np.zeros((1,1),np.uint8)
        self.writes=0
    def get_disable_simulations(self):return self.disabled
    def set_disable_simulations(self,v,i):self.disabled=v
    def wake_up(self,i):self.awake=True
    def set_transforms(self,x,i):self.pose=x;self.writes+=1
    def get_transforms(self):return self.pose
    def get_velocities(self):return np.zeros((1,6))

class TestFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        survey=json.loads((here.parent/'inputs'/'survey.json').read_bytes())
        cls.fleet=parallel_fleet.Fleet(survey)
        cls.plan=flow.arrange(cls.fleet,InspectionRoute())

    def test_no_motion_before_handoff(self):
        for i,(a,b) in enumerate(flow.WINDOWS):
            rows=[s for s in self.plan if s['cycle']==i+1]
            if i:
                entry,=[s for s in rows if s['group']=='INDEX']
                self.assertLess(entry['end'],a)
                self.assertTrue(flow.empty(entry))
            self.assertGreaterEqual(min(x['begin'] for x in rows if not flow.empty(x)),b)
            self.assertEqual(b-a,3312)
        self.assertEqual(len([s for s in self.plan if s['group']=='SUPPLY' and s['phase']=='INFEED_SETTLE']),3)

    def test_three_cells_in_operation(self):
        begin,end=flow.WINDOWS[-1]
        for n,phase in [(1,'RGB_SCAN'),(2,'WELD')]:
            s,=[s for s in self.plan if s['cycle']==n and s['phase']==phase]
            begin=max(s['begin'],begin)
            end=min(s['end'],end)
        self.assertEqual(end-begin,2400)
        self.assertGreater(min(37020+17.5*120,end)-max(37020+1.5*120,begin),0)

    def test_route_timing_and_continuity(self):
        for n in (2,3):
            s,=[s for s in self.plan if s['cycle']==n and s['phase']=='SUPPLY_TRANSPORT']
            car=self.fleet.feeds[n-1]
            self.assertAlmostEqual(s['begin']/120,self.fleet.drive_windows[n-2][0])
            self.assertEqual(s['end']-s['begin'],round(120*car.duration))
            for u in np.linspace(0,1,301):
                np.testing.assert_allclose(self.fleet.sample_b(s['begin']/120+car.duration*u),
                    car.sample(s['phase'],u),rtol=0,atol=1.e-7)
        b=self.fleet.feeds[2]
        self.assertGreater(b.hold_end,b.hold_start)
        self.assertAlmostEqual(b.hold_end-b.hold_start,26.5)

    def test_repair_has_no_new_stock(self):
        jobs=[s for s in self.plan if s['cycle']==4]
        self.assertEqual({s['part_id'] for s in jobs},{'TUBE_01'})
        self.assertEqual({s['attempt'] for s in jobs},{2})
        self.assertEqual(jobs[0]['begin'],next(s['end'] for s in self.plan if s['phase']=='BACK_LOADED'))
        self.assertEqual(jobs[0]['group'],'LOAD')
        self.assertEqual(len([s for s in jobs if s['group'] in ('INDEX','SUPPLY')]),0)

    def test_no_position_override_after_release(self):
        body=Body()
        p=np.array([1.,2.,3.])
        with self.assertRaises(RuntimeError):flow.release(body,p,1.)
        flow.simulation(body,True)
        flow.release(body,p,1.)
        self.assertTrue(body.awake)
        with self.assertRaises(RuntimeError):flow.release(body,p,1.)
        self.assertEqual(body.writes,1)

    def test_no_silent_repair(self):
        orders=[dict(part_id=parallel_line.PARTS[j],attempt=2 if i==3 else 1,decision=dict(verdict=v))
                for i,(j,v) in enumerate(zip(parallel_line.JOBS,['REWORK','PASS','FAIL','PASS']))]
        self.assertEqual(flow.summary(self.plan,self.fleet,orders)['reworks'],1)
        orders[0]['decision']['verdict']='PASS'
        with self.assertRaises(ValueError):flow.summary(self.plan,self.fleet,orders)
