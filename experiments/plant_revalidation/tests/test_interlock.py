"""Interlock contract tests, with no hardware or simulator."""
from pathlib import Path
import sys,json,unittest,gzip
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'code'))
from plant_guard import Guard,valid
from handoffs import condition,FAULTS

def signal(t,**kw):
    return {**dict(id='tube/1/WELD',source='fixture',acq=t,rx=t,
       front=.02,rear=.03,pad=0.,clamp=1.5,error=.1,tilt=.2,locked=True),**kw}
def play(p,fn,n=480):
    ctl=Guard(p,'tube/1/WELD')
    states={}
    for t in range(-30,n+1):
        states[t]=ctl.update(t,fn(t))
        if states[t] in ('GO','STOP'):break
    return states,ctl

class Contract(unittest.TestCase):
    def test_both_nominal(self):
        for p in ('P','LIVE'):
            s,c=play(p,lambda t:[signal(t)])
            self.assertEqual((max(s),s[0],c.proof),(0,'GO',0 if p=='LIVE' else -14))
    def test_delayed_and_reordered(self):
        s,_=play('LIVE',lambda t:[signal(t-4,rx=t)] if -6<=t<=23 else [signal(t),signal(t-4,rx=t)])
        self.assertEqual((s[34],s[35]),('HOLD','GO'))
    def test_early_approval_rejected_after_loss(self):
        fn=lambda t:[signal(t,rear=0 if -7<=t<169 else .5)]
        a,_=play('P',fn)
        b,_=play('LIVE',fn)
        self.assertEqual(a[0],'GO')
        self.assertEqual(b[0],'HOLD')
        self.assertEqual(b[180],'GO')
    def test_invalid_reset(self):
        for d in [{'id':'tube/2/WELD'},{'source':'other'},{'rx':55},{'acq':1},
                  {'rear':0},{'error':3.001},{'tilt':1.1},{'pad':.011},{'clamp':.99},
                  {'error':float('nan')},{'locked':False},{'front':float('inf')}]:
            s,_=play('LIVE',lambda t:[signal(t,**d)] if t==0 else [signal(t)])
            self.assertEqual((max(s),s[0]),(12,'HOLD'))
    def test_duplicate_is_not_progress(self):
        s,_=play('LIVE',lambda t:[signal(t)]*18 if t!=0 else [])
        self.assertEqual(max(s),12)
    def test_timeout_latched(self):
        s,c=play('LIVE',lambda t:[] if t>=0 else [signal(t)])
        self.assertEqual(s[480],'STOP')
        self.assertEqual(c.update(481,[signal(481)]),'STOP')
    def test_late_recovery(self):
        s,c=play('LIVE',lambda t:[] if 0<=t<469 else [signal(t)])
        self.assertEqual(s[480],'STOP')
    def test_clock_rollback(self):
        c=Guard('LIVE','tube/1/WELD')
        c.update(-1,[signal(-1)])
        self.assertEqual(c.update(-1,[signal(-1)]),'STOP')
    def test_stuck_positive_counterexample(self):
        s,_=play('LIVE',lambda t:[signal(t,rear=1.)])
        self.assertEqual(s[0],'GO') # no visibility of a hidden support failure
    def test_layout(self):
        schedule=json.loads((BASE/'audit/layout.json').read_bytes())['schedule']
        gates=[s for s in schedule if condition(s)]
        self.assertEqual(len(gates),45)
        targets=[r for r in gates if (r['cycle'],r['phase']) in FAULTS]
        self.assertEqual(len(targets),4)
        for r in targets:
            self.assertEqual(sum(s['begin']<r['end']<=s['end'] for s in schedule),1)
        self.assertEqual(len(set((s['part_id'],s['attempt'],s['group'],s['phase'],s['end']) for s in gates)),45)
if __name__=='__main__':unittest.main(verbosity=2)
