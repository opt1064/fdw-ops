"""Regression and corruption tests for the ten event logs.

    python -B -m unittest discover -s experiments/formed_recovery -p test_kpi.py -v
Set FDW_RECOVERY_DIR to the ten input schedules when working from a copy.
No GPU, simulator imports or planner imports.
"""
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

if __package__:
    from . import kpi
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import kpi


def find_inputs():
    if os.getenv('FDW_RECOVERY_DIR'):
        return Path(os.environ['FDW_RECOVERY_DIR'])
    for root in Path(__file__).resolve().parents:
        for folder in (root/'analysis',root/'FDW-Recovery'/'analysis'):
            if all((folder/(name+'.json')).is_file() for name in kpi.POLICIES):
                return folder
    raise FileNotFoundError('Set FDW_RECOVERY_DIR to the folder of recovery schedules')


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=find_inputs()
        cls.logs={name:kpi.read(cls.folder/(name+'.json')) for name in kpi.POLICIES}
        cls.result=kpi.compare(cls.logs)

    def test_reproduces_prior_and_all_elapsed_clocks(self):
        for case,times in dict(clean=(3412.9,3412.9), battery=(3464.3,3461.6),
                               robot=(3442.5,3442.5),machine=(3443.5,3443.5),
                               combined=(3524.5,3499.5)).items():
            for name,elapsed in zip(kpi.PAIRS[case],times):
                with self.subTest(name=name):
                    x=self.result[name]
                    self.assertEqual(x['duration_s'],elapsed)
                    self.assertEqual([x[k] for k in ('completed','passed','failed','inspections','reworks')],
                                     [12,8,4,16,4])
                    self.assertAlmostEqual(x['finished_per_h'],12*3600/elapsed)
                    self.assertAlmostEqual(x['accepted_per_h'],8*3600/elapsed)
                    self.assertEqual(sum(z['total'] for z in x['trips'].values()),32)
        self.assertEqual(self.result['checks']['independent_replications'],1)
        self.assertEqual(self.result['checks']['schedule_count'],10)
        self.assertAlmostEqual(self.result['delta']['throughput_gain_pct'],100*25/3499.5)
        self.assertAlmostEqual(self.result['recovery_vs_clean']['duration_s'],86.6)

    def test_wip_and_order_wait_include_delayed_releases(self):
        for name in kpi.POLICIES:
            x=self.result[name]
            self.assertEqual(x['peak_wip'],3)
            self.assertAlmostEqual(x['mean_wip'],sum(p['after_start_s'] for p in x['parts'])/x['duration_s'])
            self.assertAlmostEqual(x['mean_total_queue_s'],x['mean_lead_s']-x['mean_service_s'])
            self.assertAlmostEqual(x['mean_in_process_queue_s']+x['waits']['raw']['mean_s'],
                                   x['mean_total_queue_s'])
            for s,v in x['waits'].items():
                count=dict(rework=4,raw=12,infeed=12).get(s,16)
                ticks=sum(i['end']-i['begin'] for i in x['queue_intervals'] if i['stage']==s)
                self.assertEqual(v['count'],count)
                self.assertAlmostEqual(v['mean_s'],ticks/kpi.HZ/count)
        d=self.result['case_deltas']['clean']
        self.assertAlmostEqual(d['mean_total_queue_s'],0)
        self.assertAlmostEqual(d['mean_in_process_queue_s'],-113.016666666667)
        self.assertAlmostEqual(self.result['delta']['mean_in_process_queue_s'],-117.05)
        self.assertAlmostEqual(self.result['delta']['mean_total_queue_s'],-9.108333333333)
        self.assertAlmostEqual(self.result['recovery']['parts'][6]['fork_hold_s'],31.6)

    def test_availability_and_motion_are_distinct(self):
        for name in kpi.POLICIES:
            x=self.result[name]
            for k,u in x['resources'].items():
                self.assertAlmostEqual(u['busy_s']+u['blocked_s']+u['idle_s'],x['duration_s'])
                self.assertAlmostEqual(u['utilization_pct'],100*u['busy_s']/x['duration_s'])
                self.assertAlmostEqual(u['available_s']+u['downtime_s'],x['duration_s'])
                self.assertAlmostEqual(u['utilization_available_pct'],100*u['busy_s']/u['available_s'])
        x=self.result['recovery']
        self.assertEqual([x['resources'][k]['downtime_s'] for k in ('A','B','weld_robot','forming')],[60,0,30,45])
        self.assertEqual(x['resources']['weld_robot']['busy_s'],2560)
        f=x['faults'][0]
        self.assertEqual(f['to_carrier'],'B')
        self.assertEqual(f['resource_reused_s'],f['elapsed_clear_s'])
        self.assertAlmostEqual(f['after_clear_until_active_s'],35.0)
        self.assertAlmostEqual(f['rescheduled_by_s'],22.3)

    def test_invalid_or_absent_event(self):
        for field in ('begin','end','after','resume'):
            log=deepcopy(self.logs['recovery'])
            log['faults'][0][field]+=1
            with self.subTest(field=field), self.assertRaises(ValueError):
                kpi.analyze(log,kpi.CASES)
        log=deepcopy(self.logs['recovery'])
        log['faults'].pop(0)
        with self.assertRaisesRegex(ValueError,'missing'):
            kpi.analyze(log,kpi.CASES)
        with self.assertRaisesRegex(ValueError,'missing'):
            kpi.compare(dict(clean=self.logs['clean']))

    def test_motion_during_outage_rejected(self):
        for kind in kpi.CASES:
            log=deepcopy(self.logs['recovery'])
            f=next(f for f in log['faults'] if f['kind']==kind)
            if kind=='machine':
                log['forming'][9]['begin']-=1
            else:
                phase='BYPASS_STOCK' if kind=='battery' else 'PICK_APPROACH'
                row=next(s for s in log['sequence'] if s['phase']==phase and s['begin']>=f['begin'])
                if kind=='battery':
                    row['carrier']='A'
                else:
                    row['begin']-=1
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError,'unavailable resource'):
                kpi.fault_checks(log,{},kpi.CASES)

    def test_false_dispatch_or_early_rebid_rejected(self):
        for field,val in (('to_carrier','A'),('from_carrier','B')):
            log=deepcopy(self.logs['recovery'])
            log['faults'][0][field]=val
            with self.assertRaises(ValueError):
                kpi.analyze(log,kpi.CASES)
        log=deepcopy(self.logs['recovery'])
        decision=next(s for s in log['dispatches'] if s['part_id']=='TUBE_03' and s['kind']=='raw')
        decision['tick']-=1
        with self.assertRaisesRegex(ValueError,'reallocation'):
            kpi.analyze(log,kpi.CASES)

    def test_prior_history_and_prefault_slack_preserved(self):
        for field in ('sequence','dispatches','forming'):
            log=deepcopy(self.logs['robot_recovery'])
            log[field][0]['begin' if field!='dispatches' else 'tick']+=1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,'earlier decisions'):
                kpi.check_preplans(dict(self.logs,robot_recovery=log))
        log=deepcopy(self.logs['recovery'])
        log['faults'][2]['before']+=1
        with self.assertRaisesRegex(ValueError,'prefault'):
            kpi.check_preplans(dict(self.logs,recovery=log))

    def test_different_defect_or_manipulated_score(self):
        log=deepcopy(self.logs['recovery'])
        row=log['orders'][-1]['decision']
        row['gap_mm']-=1
        with self.assertRaisesRegex(ValueError,'optical'):
            kpi.analyze(log,kpi.CASES)
        row['score']=round(1-row['gap_mm']/100,2)
        with self.assertRaisesRegex(ValueError,'unmatched material'):
            kpi.compare(dict(self.logs,recovery=log))

    def test_missing_job_or_identity_rejected(self):
        for field in ('dispatches','orders','forming'):
            log=deepcopy(self.logs['recovery'])
            log[field].pop()
            with self.subTest(field=field), self.assertRaises(ValueError):
                kpi.analyze(log,kpi.CASES)
        log=deepcopy(self.logs['recovery'])
        log['orders'].append(deepcopy(log['orders'][0]))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            kpi.analyze(log,kpi.CASES)

    def test_inconsistent_motion_duration_rejected(self):
        log=deepcopy(self.logs['recovery'])
        row=next(s for s in log['sequence'] if s['phase']=='BACK_EMPTY')
        row['end']-=1
        with self.assertRaisesRegex(ValueError,'travel duration'):
            kpi.analyze(log,kpi.CASES)
        log=deepcopy(self.logs['recovery'])
        row=next(s for s in log['sequence'] if s['phase']=='WELD')
        row['end']-=1
        with self.assertRaisesRegex(ValueError,'service times'):
            kpi.compare(dict(self.logs,recovery=log))

    def test_valid_export_roundtrip_does_not_touch_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            expected={n+'.json':kpi.digest(self.folder/(n+'.json')) for n in kpi.POLICIES}
            result=kpi.run(self.folder,out)
            self.assertEqual(result['inputs_sha256'],expected)
            self.assertEqual(expected,{n:kpi.digest(self.folder/n) for n in expected})
            self.assertEqual(kpi.read(out/'metrics.json'),result)
            ET.parse(out/'comparison.svg')
            self.assertIn('3,499.5',(out/'comparison.md').read_text(encoding='utf8'))
            for name,n in dict(resources=80,parts=120,attempts=160,waits=80,scenarios=10,faults=12).items():
                with (out/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
                    self.assertEqual(len(list(csv.DictReader(f))),n)

    def test_wrong_prior_reference_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with self.assertRaisesRegex(ValueError,'original'):
                kpi.run(self.folder,out,self.folder/'jit.json')
            self.assertEqual(list(out.iterdir()),[])


if __name__=='__main__':
    unittest.main()
