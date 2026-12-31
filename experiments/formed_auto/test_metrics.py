"""Independent checks for 12-sheet benchmark schedules and rejection of corrupted events.

Run with python -B -m unittest discover -s experiments/formed_auto -p test_metrics.py
or set FDW_SCHEDULE_DIR to a directory containing batch.json, dynamic.json, no_credit.json.
"""
import csv
import json
import os
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

if __package__:
    from .metrics import analyze, compare, export, HZ, START
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from metrics import analyze, compare, export, HZ, START


def schedules():
    policies = ('batch', 'dynamic', 'no_credit')
    if 'FDW_SCHEDULE_DIR' in os.environ:
        folder = Path(os.environ['FDW_SCHEDULE_DIR'])
        return [json.loads((folder/(k+'.json')).read_bytes()) for k in policies]
    for root in Path(__file__).resolve().parents:
        for folder in (root/'analysis', root/'FDW-AutoFlow'/'analysis'):
            if all((folder/(k+'.json')).exists() for k in policies):
                return [json.loads((folder/(k+'.json')).read_bytes()) for k in policies]
    here = Path(__file__).resolve()
    ref = next((here.parents[3]/'FDW-Flow'/'raw').glob('formed_line_*.json'), None)
    if ref is None:
        raise FileNotFoundError('Set FDW_SCHEDULE_DIR to the 12-sheet analysis directory')
    sys.path.insert(0, str(here.parents[2]))
    from experiments.formed_auto.dispatch import build
    return [build(json.loads(ref.read_bytes()), 12, k) for k in policies]


class MetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch, cls.dynamic, cls.no_credit = schedules()
        cls.results = compare(cls.batch, cls.dynamic)
        cls.results['no_credit'] = compare(cls.batch, cls.no_credit)['dynamic']

    def test_horizon_counts_and_rates(self):
        for policy, seconds in [('batch', 4*1195), ('dynamic', 3412.9), ('no_credit', 3461.3)]:
            with self.subTest(policy=policy):
                x = self.results[policy]
                self.assertEqual([x[k] for k in ('completed','passed','failed','inspections','reworks')],
                                 [12,8,4,16,4])
                self.assertEqual(x['duration_s'], seconds)
                self.assertAlmostEqual(x['accepted_per_h'], 8*3600/seconds)
                self.assertAlmostEqual(x['finished_per_h'], 12*3600/seconds)
                self.assertAlmostEqual(x['resources']['forming']['busy_s'], 12*27.6)
                self.assertEqual(x['passes'][0]['wait_s']['raw'],0)
                self.assertEqual(x['passes'][0]['sort_end_s'], (44100-START)/HZ)
                for u in x['resources'].values():
                    self.assertAlmostEqual(u['busy_s']+u['blocked_s']+u['idle_s'], seconds)
                    self.assertAlmostEqual(u['utilization_pct'],100*u['busy_s']/seconds)
                    self.assertLessEqual(u['utilization_pct'],u['occupancy_pct'])
                self.assertEqual(sum(v['total'] for v in x['trips'].values()),32)
                self.assertEqual(len({p['part_id'] for p in x['parts']}),12)

    def test_wait_denominator_and_accounting(self):
        for key in ('batch','dynamic','no_credit'):
            data = self.results[key]
            for p in data['parts']:
                attempts = [r for r in data['passes'] if r['part_id']==p['part_id']]
                self.assertAlmostEqual(p['lead_s'], sum(r['service_s']+sum(r['wait_s'].values()) for r in attempts))
                self.assertEqual(p['verdict'],attempts[-1]['verdict'])
                self.assertNotIn(p['verdict'],('REWORK',))
            for k,v in data['waits'].items():
                self.assertEqual(v['count'],dict(raw=12,infeed=12,rework=4).get(k,16))
                ticks = sum(g['end']-g['begin'] for g in data['queue_intervals'] if g['stage']==k)
                self.assertAlmostEqual(v['total_s'],ticks/HZ)
                self.assertAlmostEqual(v['mean_s'],ticks/HZ/v['count'])
        for k,wait in [('batch',374),('dynamic',0),('no_credit',187.4)]:
            self.assertAlmostEqual(self.results[k]['waits']['rework']['mean_s'], wait)

    def test_held_load_is_not_active_travel(self):
        x,y = self.results['batch'],self.results['dynamic']
        self.assertEqual(x['resources']['B']['blocked_by_phase_s']['STAGED'],4*26.5)
        for vehicle in 'AB':
            self.assertEqual(y['resources'][vehicle]['blocked_by_phase_s']['HELD_LOAD'],2*43.6)
        self.assertAlmostEqual(y['waits']['outbound']['mean_s'],(4*43.6+6*.4)/16)
        self.assertAlmostEqual(y['waits']['infeed']['total_s'],y['resources']['feeder']['blocked_by_phase_s']['ON_FORK'])

    def test_runtime_extension_does_not_pad_utilization(self):
        src = deepcopy(self.dynamic)
        departed = {r['cycle']:r['begin'] for r in src['sequence'] if r['phase']=='TRANSPORT'}
        expanded=[]
        for r in src['sequence']:
            if r['group']=='DELIVER' and r['phase']=='AMR_CLEAR' and r['end']<departed[r['cycle']]:
                r.update(motion_end=r['end'],end=departed[r['cycle']])
                expanded.append(r)
        self.assertEqual(len(expanded),4)
        self.assertEqual(analyze(src),self.results['dynamic'])
        expanded[0]['end']+=1
        with self.assertRaisesRegex(ValueError, 'hold extension'):
            analyze(src)

    def test_duplicate_and_orphan_inspection(self):
        for mode in ('duplicate','missing','wrong_id','late','unverified','wrong_rack','wrong_attempt'):
            with self.subTest(mode), self.assertRaises(ValueError):
                src = deepcopy(self.dynamic)
                row = src['orders'][0]
                if mode=='duplicate':
                    src['orders'].append(row)
                elif mode=='missing':
                    src['orders'].pop()
                elif mode=='wrong_id':
                    row['decision']['part_id']='TUBE_02'
                elif mode=='late':
                    row['tick']+=1
                elif mode=='unverified':
                    row['decision'].pop('valid')
                elif mode=='wrong_rack':
                    row['decision']['rack']='SHIPPING'
                else:
                    row['decision']['attempt']=2
                analyze(src)

    def test_missing_or_invalid_staging(self):
        src = deepcopy(self.batch)
        src['staging'][0]['begin']+=1
        with self.assertRaisesRegex(ValueError, 'staging'):
            analyze(src)
        src['staging']=[]
        with self.assertRaisesRegex(ValueError, 'staging'):
            analyze(src)

    def test_overlapping_resource(self):
        src = deepcopy(self.dynamic)
        empty = next(r for r in src['sequence'] if r['phase']=='BACK_EMPTY')
        src['sequence'].append(empty)
        with self.assertRaisesRegex(ValueError, 'conflict'):
            analyze(src)

    def test_broken_chronology(self):
        for mode in ('reweld_early','missing_route','wrong_cycle','load_early','missing_sort'):
            with self.subTest(mode), self.assertRaises(ValueError):
                src = deepcopy(self.dynamic)
                seq = src['sequence']
                if mode=='reweld_early':
                    next(d for d in src['dispatches'] if d['kind']=='repair')['tick'] = 0
                elif mode=='missing_route':
                    src['sequence'] = [r for r in seq if r['phase']!='BACK_LOADED']
                elif mode=='wrong_cycle':
                    seq[0]['cycle'] = 2
                elif mode=='load_early':
                    src['forming'][-1]['end']+=200000
                    src['forming'][-1]['begin']+=200000
                else:
                    seq.remove(next(r for r in seq if r['group']=='SORT'))
                analyze(src)

    def test_invalid_carrier(self):
        src = deepcopy(self.dynamic)
        next(r for r in src['sequence'] if r['phase']=='SUPPLY_DOCK')['carrier']='B'
        with self.assertRaisesRegex(ValueError,'carrier'):
            analyze(src)
        src = deepcopy(self.dynamic)
        src['dispatches'].pop()
        with self.assertRaisesRegex(ValueError,'vehicle decision'):
            analyze(src)

    def test_unpaired_inputs(self):
        src = deepcopy(self.dynamic)
        src['orders'][0]['decision']['gap_mm']+=1
        with self.assertRaisesRegex(ValueError,'defect profiles'):
            compare(self.batch,src)
        src = deepcopy(self.dynamic)
        next(r for r in src['sequence'] if r['phase']=='WELD')['end']-=1
        with self.assertRaisesRegex(ValueError,'processing times'):
            compare(self.batch,src)

    def test_output_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            export(self.results,root)
            self.assertEqual(self.results,json.loads((root/'metrics.json').read_bytes()))
            ET.parse(root/'comparison.svg')
            for file in ('attempts','resources','waits'):
                with (root/(file+'.csv')).open(encoding='utf-8-sig',newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows),3*(16 if file=='attempts' else 8))
                self.assertEqual({r['policy'] for r in rows},{'batch','dynamic','no_credit'})
            self.assertIn('이산사건',(root/'comparison.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
