"""Small adversarial fixtures. These unit tests are not simulation evidence."""
import gzip
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit_adaptive as audit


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
        eta=f['begin']+120*{'battery':48,'robot':42,'machine':33}[k]
        for e,tick in zip(audit.EVENTS,(f['begin'],f['begin'],f['begin']+1440,f['end'],t)):
            rows.append(dict(event=e,resource=res,part_id=part,tick=tick,fault=k))
            if e=='REPLANNED':
                rows[-1].update({field:v for field,v in f.items() if field!='kind'})
                rows[-1].update(end=eta,resume=eta,after=f['after'] if k=='battery' else eta)
            if e=='FORECAST_UPDATED':
                rows[-1].update(old_end=eta,after=f['after'],end=f['end'],resume=f['resume'])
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
                                (5,'soc_pct',14),(6,'tick',37199),(4,'old_end',123),
                                (4,'tick',31441),(4,'end',37201),(4,'after',39999)):
            rows = events(c)
            rows[idx][field] = value
            with self.assertRaises(ValueError):
                audit.journal(rows,c)

    def test_noncausal_or_lost_revision(self):
        c = audit.timing(schedule())
        rows = events(c)
        pending = [i for i,e in enumerate(rows) if e['event']=='FORECAST_UPDATED']
        self.assertEqual(len(pending),3)
        for i in pending:
            with self.subTest(index=i):
                with self.assertRaises(ValueError):
                    audit.journal(rows[:i]+rows[i+1:],c)
                rows[i]['tick']+=1
                with self.assertRaises(ValueError):
                    audit.journal(rows,c)
                rows[i]['tick']-=1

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


class Adaptation(unittest.TestCase):
    def test_update_history_is_independent_of_summary(self):
        c=audit.timing(schedule())
        rows=events(c)
        updates=[dict(r,**{k:v for k,v in c['faults'][r['fault']].items() if k!='kind'})
                 for r in rows if r['event']=='FORECAST_UPDATED']
        rows=[dict(r,**{k:v for k,v in c['faults'][r['fault']].items() if k!='kind'})
              if r['event']=='FORECAST_UPDATED' else r for r in rows]
        x=audit.forecast_history(rows,updates,c)
        self.assertEqual([v['shift_s'] for v in x.values()],[12,-12,12])
        updates[1]['old_end']+=1
        with self.assertRaises(ValueError):
            audit.forecast_history(rows,updates,c)

    def test_weld_partition_and_overlap(self):
        seq=[]
        for n in range(1,17):
            t=n*100
            for g,p,i,j in [('LOAD','APPROACH_OPEN',0,20),('TRACE','PREFLOW',20,22),
                            ('TRACE','WELD',22,42),('RELEASE','UNCLAMP',42,44),
                            ('DELIVER','PICK_APPROACH',51,60),('DELIVER','AMR_CLEAR',60,72)]:
                seq.append(dict(cycle=n,group=g,phase=p,part_id='RAW',attempt=1,
                                begin=t+i,end=t+j))
        r=audit.weld_occupancy(seq)
        self.assertEqual(r['arc_s'],16*20/120)
        self.assertEqual(r['arrival_wait_s']['fresh'],15*28/120)
        self.assertEqual(r['on_jig_wait_s'],16*7/120)
        # A delivery may wait on an AMR but the arm itself is free.
        seq[5]['motion_end']=seq[5]['end']
        seq[5]['end']+=8
        self.assertEqual(audit.weld_occupancy(seq),r)
        seq[6]['begin']=seq[5]['motion_end']-1
        with self.assertRaisesRegex(ValueError,'next load'):
            audit.weld_occupancy(seq)

    def test_bids_use_initial_signal_and_choose_vehicle(self):
        d=dict(dispatches=[],sequence=[])
        for n in range(3,13):
            p=f'TUBE_{n:02d}'
            offers=[dict(carrier=k,outbound=q,berth_idle_s=delay,load_s=70+delay,
                         imbalance=1,ready_tick=48*120 if n==3 and k=='A' else 0)
                    for k,q,delay in [('A','B',15),('B','A',10)]]
            d['dispatches'].append(dict(part_id=p,attempt=1,kind='raw',bids=offers,
                                        tick=0,carrier='B'))
            d['sequence'].append(dict(part_id=p,attempt=1,group='SUPPLY',
                                      phase='SUPPLY_DOCK',end=9600,carrier='B'))
        self.assertEqual(len(audit.quote_checks(d,0)),10)
        first=d['dispatches'][0]['bids'][0]
        first['ready_tick']=60*120
        with self.assertRaisesRegex(ValueError,'before observation'):
            audit.quote_checks(d,0)
        first['ready_tick']=48*120
        first['berth_idle_s']=2
        with self.assertRaisesRegex(ValueError,'ignores'):
            audit.quote_checks(d,0)

    def test_passive_layout_has_no_added_contacts(self):
        bg=dict(root='/World/FDW',layout='layout',static_visual_prims=100,added_colliders=0,
                signal_bases_stage_m=dict(A=[1,2,3],B=[2,3,4],C=[3,4,5]))
        self.assertEqual(audit.workshop(dict(background=bg))['added_colliders'],0)
        bg['added_colliders']=1
        with self.assertRaisesRegex(ValueError,'background'):
            audit.workshop(dict(background=bg))


if __name__ == '__main__':
    unittest.main()
