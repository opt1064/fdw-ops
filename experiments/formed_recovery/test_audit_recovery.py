"""Small adversarial fixtures. These unit tests are not simulation evidence."""
import gzip
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit_recovery as audit


def schedule():
    seq,forming,faults = [],[],[]
    def step(i,g,p,a,b,v=None,att=1):
        seq.append(dict(part_id=f'TUBE_{i:02d}',attempt=att,group=g,phase=p,begin=a,end=b,carrier=v))
    def stop(k,t,before,after,**kw):
        res,part,seconds = audit.SCENARIO[k]
        faults.append(dict(kind=k,part_id=part,resource=res,begin=t,end=t+seconds*120,resume=t+seconds*120,
                           before=before,after=after,**kw))
    for i in range(1,13):
        t = (i-1)*20000
        start = t-3312 if i==1 else t-3552
        forming.append(dict(part_id=f'TUBE_{i:02d}',begin=start,end=start+3312))
        step(i,'SUPPLY','INFEED_SETTLE',t,t+120,'B' if i==3 else 'A')
    step(2,'VISION','RGB_SCAN',26400,30000)
    step(1,'DELIVER','PICK_APPROACH',37200,37560,'A',2)
    step(1,'DELIVER','TRANSPORT',41400,45384,'A',2)
    step(6,'RELEASE','UNCLAMP',111640,112000)
    step(6,'DELIVER','PICK_APPROACH',115600,115960,'B')
    step(7,'VISION','RGB_SCAN',171048,174648,None,2)
    stop('battery',30000,35340,40000,from_carrier='A',to_carrier='B')
    stop('robot',112000,112048,115600)
    stop('machine',171048,175404,176448)
    return dict(n=12,hz=120,sequence=seq,forming=forming,faults=faults)


def events(checks):
    rows = [dict(event='RACK_SELECTED',part_id='TUBE_02',attempt=1)]
    for k,(res,part,_) in audit.SCENARIO.items():
        f = checks['faults'][k]
        t = checks['restart'][k]
        for e,tick in zip(audit.EVENTS,(f['begin'],f['begin'],f['end'],t)):
            rows.append(dict(event=e,resource=res,part_id=part,tick=tick,fault=k))
            if e=='REPLANNED':
                rows[-1].update({field:v for field,v in f.items() if field!='kind'})
            if k=='battery' and e in ('FAULT_DETECTED','RESOURCE_READY'):
                rows[-1]['soc_pct'] = 14 if e=='FAULT_DETECTED' else 80
            if k=='battery' and e=='REPLANNED':
                d = dict(part_id='TUBE_03',kind='raw',carrier='B',attempt=1)
                rows.append(dict(event='DISPATCH',dispatch=d,tick=tick))
        if k=='machine':
            rows.append(dict(event='FORMING_STARTED',part=part,tick=t))
        else:
            p,n = ('TUBE_01',2) if k=='battery' else (part,1)
            rows.append(dict(event='PHASE_STARTED',part_id=p,attempt=n,group='DELIVER',
                             phase='PICK_APPROACH',begin=t))
    return rows


class Timing(unittest.TestCase):
    def test_ordered(self):
        c = audit.timing(schedule())
        self.assertEqual(c['restart'],dict(battery=37200,robot=115600,machine=176448))
        self.assertEqual(len(audit.journal(events(c),c)),3)

    def test_wrong_carrier_or_repair(self):
        for index,key,value in ((2,'carrier','A'),(13,'attempt',1),(17,'attempt',1)):
            with self.subTest(index=index):
                d = schedule()
                d['sequence'][index][key] = value
                with self.assertRaises(ValueError):
                    audit.timing(d)

    def test_short_settle(self):
        d = schedule()
        d['sequence'][2]['begin'] -= 1
        with self.assertRaisesRegex(ValueError,'settling'):
            audit.timing(d)

    def test_short_outage(self):
        d = schedule()
        d['faults'][1]['end'] -= 1
        with self.assertRaisesRegex(ValueError,'duration'):
            audit.timing(d)

    def test_stale_or_wrong_alarm_details(self):
        c = audit.timing(schedule())
        for idx,field,value in ((1,'soc_pct',81),(2,'after',39999),(2,'to_carrier','A'),
                                (4,'soc_pct',14),(5,'tick',37199)):
            rows = events(c)
            rows[idx][field] = value
            with self.assertRaises(ValueError):
                audit.journal(rows,c)

    def test_missing_doubled_or_late_alarm(self):
        c = audit.timing(schedule())
        rows = events(c)
        for bad in (rows[1:],rows[:2]+rows[3:],rows[:2]+rows[1:],
                    rows[:2]+[rows[3],rows[2]]+rows[4:]):
            with self.assertRaises(ValueError):
                audit.journal(bad,c)


def world():
    pending = dict(TUBE_10=dict(kind='pending'))
    tube = dict(kind='jig',support_n=[1.]*4,pads_n=[0.]*2,center_m=[0.]*3,axis=[0.,1.,0.])
    return [dict(step=1,carriers=[[0.]*4,[3.,0.,0.,0.]]),
            dict(step=2,carriers=[[0.]*4,[5.,0.,0.,0.]]),
            dict(step=3,carriers=[[2.,0.,0.,0.],[5.,0.,0.,0.]]),
            dict(step=4,q_rad=[0.]*6), dict(step=5,q_rad=[0.]*6,tubes=dict(TUBE_06=tube)),
            dict(step=6,q_rad=[.1]*6), dict(step=7,tubes=pending),
            dict(step=8,tubes=pending,forming=dict(part_id='TUBE_10',frame=0,phase='SHEET'))]


def measure(records):
    c = dict(faults={k:dict(begin=t) for k,t in zip(audit.SCENARIO,(1,4,7))},
             restart=dict(battery=2,robot=5,machine=8),first_transport_end=3,pickup_end=6)
    buf = io.BytesIO(gzip.compress(('\n'.join(map(json.dumps,records))).encode()))
    with patch.object(audit.gzip,'open',return_value=gzip.GzipFile(fileobj=buf)):
        return audit.check_feedback(Path('synthetic.json'),c,[0.]*3,range(9))


class Feedback(unittest.TestCase):
    def test_stopped_then_moving(self):
        self.assertEqual(measure(world())['robot']['min_saddle_N'],2.)

    def test_one_bad_sample(self):
        for t,changes in ((2,dict(carriers=[[.01]*4,[5.]*4])),
                          (2,dict(carriers=[[0.]*4,[3.,0.,0.,0.]])),
                          (3,dict(carriers=[[0.]*4,[5.]*4])),
                          (5,dict(q_rad=[.1]*6)),(6,dict(q_rad=[0.]*6)),
                          (7,dict(forming=dict(frame=0))),
                          (8,dict(forming=dict(part_id='TUBE_10',frame=1,phase='SHEET')))):
            with self.subTest(t=t):
                rows = world()
                rows[t-1].update(changes)
                with self.assertRaises(ValueError):
                    measure(rows)

    def test_loss_of_jig_support(self):
        rows = world()
        rows[4]['tubes']['TUBE_06']['support_n'][:2] = [0.,0.]
        with self.assertRaisesRegex(ValueError,'lost support'):
            measure(rows)


if __name__ == '__main__':
    unittest.main()
