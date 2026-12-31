"""Test the hold sensor paths for every kind of handoff, including both carriers."""
import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from handoffs import hold_channels,condition,POINTS,read_sample
RACKS=['SHIPPING','SHIPPING2','REJECT','REWELD']

class TestChannels(unittest.TestCase):
    def test_all_supports_can_change(self):
        for (group,phase),kind in POINTS.items():
            for car in (['A','B'] if kind=='cradle' else [None]):
                for k in (RACKS if kind=='rack' else [None]):
                    s=dict(group=group,phase=phase,carrier=car,cycle=1)
                    number={'jig':0,'torch':0,'cradle':36 if car=='B' else 4,'inspection':8,'rack':20+4*RACKS.index(k) if k else None}[kind]
                    key={'jig':'source_n','torch':'source_n','cradle':'cradle_n','inspection':'target_n','rack':'rack_n'}[kind]
                    v=[0.]*40
                    v[number:number+4]=[1,2,3,4]
                    if kind=='torch':v[12:16]=[1.,2.,3.,4.]
                    pos=[1.,2.,3.,.2]
                    def refreshed():
                        a=hold_channels(s,v.copy(),RACKS,pos,k)
                        if kind=='cradle':
                            self.assertEqual(a['cradle_m'],pos[:3])
                            self.assertEqual(a['yaw_rad'],pos[3])
                        return a[key][k] if kind=='rack' else a[key]
                    self.assertEqual(refreshed(),[1,2,3,4])
                    v[number+2:number+4]=[0.,0.]
                    pos[0]=10.
                    self.assertEqual(refreshed(),[1,2,0.,0.])
                    v[16]=1.
                    with self.assertRaises(ValueError):refreshed()
    def test_missing_or_bad_carrier(self):
        s=dict(group='SUPPLY',phase='SUPPLY_DOCK',carrier='B')
        for f,car in [([0.]*36,[0.]*4),([0.]*40,[0.]*3),([0.]*40,[float('nan')]*4),([0.]*39+[float('nan')],[0.]*4)]:
            with self.assertRaises(ValueError):hold_channels(s,f,RACKS,car,None)
        with self.assertRaises(ValueError):hold_channels(s,[0.]*4+[2.]*4+[0.]*32,RACKS,[0.]*4,None)
    def test_rack_order(self):
        s=dict(group='SORT',phase='RETRACT_OPEN')
        with self.assertRaises(ValueError):hold_channels(s,[0.]*40,RACKS,None,'other')
        with self.assertRaises(ValueError):hold_channels(s,[0.]*28+[1.]*4+[0.]*8,RACKS,None,'SHIPPING')
if __name__=='__main__':unittest.main(verbosity=2)
