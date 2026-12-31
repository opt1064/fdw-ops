"""Run on synthetic corruption probes without an Isaac installation."""
import copy
import unittest
from oracle import BARRIERS,PLAN,LAYOUT,kind,boundary,observation,acceptable,successor
from handoff_audit import check_gate,packet_stream


def make(phase,cycle,policy='LIVE'):
    i=next(i for i in BARRIERS if PLAN[i]['phase']==phase and PLAN[i]['cycle']==cycle)
    s=PLAN[i]
    ref=LAYOUT['jig'] if kind(s)=='torch' else LAYOUT['bench']
    direction=[0.,1.,0.] if kind(s)=='torch' else [1.,0.,0.]
    a=dict(xyz=ref,ref=ref,refaxis=direction,axis=direction,pads=[0.,0.],
           clamps=[2.]*4,rails=[1.]*4,gripper_xyz_m=[.5,.5,.5],
           locks=dict(torch_flange=True,gripper_flange=False,torch_rack=False,gripper_rack=True))
    tag={(1,'VERIFY_TORCH'):'delay',(1,'PREFLOW'):'noise',(3,'RGB_SCAN'):'drop',
         (4,'PREFLOW'):'combined'}.get((cycle,phase),'clean')
    stop=0 if tag=='clean' or policy=='P' else 180
    truth=observation(s,a)
    events=[]
    packets=packet_stream(s,{t:truth for t in range(-30,stop+1)},tag)
    for t in range(-30,stop+1):
        ready='READY' if t<0 else 'GO'
        state=ready if t<0 or t==stop else 'HOLD'
        streak=t+31 if t< -7 or tag=='clean' else max(t-168,0)
        events.append(copy.deepcopy(dict(boundary(i),t=t,wall=s['end']+t,policy=policy,fault=tag,
                        q=[0.]*6,q2=[0.]*6,cmd=[0.]*6,cmd2=[0.]*6,truth=truth,packets=packets[t],
                        state=state,p_state=ready,streak=streak,proof=t if policy=='LIVE' else -14,
                        actual=a,tcp_m=[.1]*3,torch_tcp_m=[.3]*3,arc=False)))
    return i,events


class TestOracle(unittest.TestCase):
    def test_schedule_signature(self):
        self.assertEqual(len(BARRIERS),45)
        self.assertEqual([i for i in BARRIERS if successor(i) is None],[316])
        self.assertEqual(PLAN[successor(247)]['attempt'],2)
        self.assertEqual(PLAN[successor(237)]['part_id'],'TUBE_01')

    def test_all_injected(self):
        for cycle,phase in [(1,'VERIFY_TORCH'),(1,'PREFLOW'),(3,'RGB_SCAN'),(4,'PREFLOW')]:
            for policy in ('P','LIVE'):
                i,e=make(phase,cycle,policy)
                out=check_gate(i,e,None,0)
                self.assertEqual(out['held_observed'],180 if policy=='LIVE' else 0)
                self.assertEqual(out['actual_evidence_ok'],policy=='LIVE')
                self.assertFalse(out['shadow_P_evidence_ok'])
                self.assertTrue(out['shadow_P_physical_ok'])

    def test_missing_at_capture_includes_empty_ticks(self):
        for cycle,phase,expected in [(1,'VERIFY_TORCH',176),(3,'RGB_SCAN',176),(4,'PREFLOW',117),(1,'PREFLOW',0)]:
            i,e=make(phase,cycle)
            self.assertEqual(check_gate(i,e,None,0)['absent_at_capture_tick'],expected)

    def test_clock_corruption(self):
        i,e=make('VERIFY_TORCH',1)
        e[32]['wall']+=1
        with self.assertRaises(ValueError):check_gate(i,e,None,0)

    def test_early_start(self):
        i,e=make('RGB_SCAN',3)
        e[32]['state']='GO'
        with self.assertRaises(ValueError):check_gate(i,e,None,0)

    def test_target_change(self):
        i,e=make('PREFLOW',4)
        e[61]['cmd'][3]=.1
        with self.assertRaises(ValueError):check_gate(i,e,None,0)

    def test_pose_falsification(self):
        i,e=make('PREFLOW',1)
        e[61]['truth']['error']=0.8
        with self.assertRaises(ValueError):check_gate(i,e,None,0)

    def test_missing_force(self):
        i,e=make('PREFLOW',1)
        e[41]['actual']['rails'][2:]=[0.,0.]
        m=observation(PLAN[i],e[41]['actual'])
        self.assertFalse(acceptable(m,True))
        with self.assertRaises(ValueError):check_gate(i,e,None,0)

    def test_wrong_attempt_or_timestamp(self):
        for key,v in [('acq',-6),('id','TUBE_01/1/TRACE/PREFLOW/14916')]:
            i,e=make('PREFLOW',4)
            e[-1]['packets'][0][key]=v
            with self.assertRaises(ValueError):check_gate(i,e,None,0)

    def test_partial_is_not_go(self):
        i,e=make('PREFLOW',1)
        row=check_gate(i,e[:-4],None,0,partial=True)
        self.assertIsNone(row['go_step'])
        self.assertEqual(row['state'],'HOLD')
        with self.assertRaises(ValueError):check_gate(i,e[:-4],None,0)


if __name__=='__main__':
    unittest.main(verbosity=2)
