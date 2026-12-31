"""Unit checks against production LiveGuard, no simulator startup or hardware."""
import copy
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from gate import LiveGuard, message, measurement, immediate

CASES = json.loads((ROOT / 'inputs' / 'cases.json').read_bytes())
KEY = dict(order='JOB_T', part='TUBE_T', op='WELD', attempt=2)
HEALTHY = dict(xyz=[0.04, -0.2, 0.13], axis=[0., 1., 0.], rails=[.7]*4, clamps=[2.1]*4,
               clear=250., pad=0., locks=dict(gripper_flange=False, torch_flange=True,
                                              gripper_rack=True, torch_rack=False))


def frame(t, **overrides):
    sample = dict(acq=t, rx=t, source='fixture', id=dict(KEY), valid=True,
                  sample=copy.deepcopy(HEALTHY))
    sample.update(overrides)
    return sample


def state(acq=0, rx=1, rev=1, valid=True, key=KEY):
    v = dict(measurement([HEALTHY]*12), valid=valid)
    return message(key, acq, 'state', value=v, rev=rev, rx=rx)


def done(guard, rx=5, key=KEY):
    return message(key, 0, 'done', value='DONE', result=guard.rid, rx=rx)


def run_guard(policy='LIVE', end=45, transform=None, packets=None, omit=()):
    guard = LiveGuard(dict(KEY), policy)
    msgs = [state(), done(guard)] if packets is None else packets(guard)
    output = {}
    for t in range(-20, end+1):
        if t in omit:
            continue
        local = frame(t) if transform is None else transform(t)
        output[t] = guard.update(t, local, [e for e in msgs if e['rx'] == t])
    return guard, output


def starts(steps):
    return [tick for tick, entry in steps.items() if entry[2]]


def actions(g, kind):
    return [e for e in g.history if e['event'] == kind]


class Admission(unittest.TestCase):
    def test_baseline_and_live_first_admission(self):
        for p in ('P', 'LIVE'):
            g, s = run_guard(p)
            self.assertEqual(starts(s), [19])
            self.assertEqual(len(actions(g,'dispatch')), 1)
            self.assertEqual(actions(g,'dispatch')[0]['proof_acq'], 0 if p=='P' else 19)
            self.assertTrue(all(s[t][0]=='MOVE' for t in range(19,46)))

    def test_all_historical_timings_under_permanent_support_loss(self):
        self.assertEqual(len(CASES), 18)
        for c in CASES:
            def packets(g):
                p = [state(c['state_acq'], c['state_rx']), done(g, c['due'])]
                if c['negative_rx'] is not None:
                    p.append(state(c['change'], c['negative_rx'], rev=2, valid=False))
                return p
            def samples(t):
                pkt = frame(t)
                if t>=c['change']:
                    pkt['sample']['rails'][2:] = [0., 0.]
                return pkt
            with self.subTest(trace=c['trace']):
                _, base = run_guard('P', end=490, transform=samples, packets=packets)
                g, live = run_guard('LIVE', end=490, transform=samples, packets=packets)
                self.assertEqual(starts(base), [c['old_start']])
                self.assertEqual(starts(live), [])
                self.assertEqual(live[c['change']][:2], ('HOLD','rear_loss'))
                self.assertEqual(live[479][0], 'HOLD')
                self.assertEqual(live[480][0], 'STOP')
                self.assertEqual(actions(g,'stop')[0]['cause'], 'revalidation_timeout')

    def test_cancel_same_tick_and_resume_only_after_12(self):
        g, s = run_guard(transform=lambda t: None if t==19 else frame(t))
        self.assertEqual(s[19][0], 'HOLD')
        self.assertTrue(all(s[t][0]=='RECHECK' for t in range(20,31)))
        self.assertEqual(starts(s), [31])
        self.assertEqual(actions(g,'dispatch')[0]['proof_acq'],31)

    def test_discontinuous_sample_restarts_stability_count(self):
        _, s = run_guard(transform=lambda t: None if t in (18,29) else frame(t))
        self.assertEqual(starts(s), [41])
        _, s = run_guard(omit=(17,18))
        self.assertEqual(starts(s), [30])

    def test_missing_local_cannot_be_replaced_by_wire(self):
        g, s = run_guard(end=510, transform=lambda t: None if t>=3 else frame(t))
        self.assertEqual(starts(s), [])
        self.assertEqual(s[480][0], 'STOP')
        self.assertTrue(g.abort)

    def test_local_stale_wrong_source_or_identity_invalid(self):
        for patch in [dict(acq=18),dict(rx=18),dict(source='other'),dict(valid=False),
                      dict(id=dict(KEY,attempt=1)),dict(id=dict(KEY,part='TUBE_B')),
                      dict(id=dict(KEY,op='SHIP')),dict(id=dict(KEY,order='OTHER'))]:
            with self.subTest(patch=patch):
                _,s = run_guard(transform=lambda t:frame(t,**patch) if t==19 else frame(t))
                self.assertEqual(s[19][0], 'HOLD')
                self.assertEqual(starts(s), [31])

    def test_invalid_measurements_fail_closed(self):
        for field,v in (('pad',.011),('pad',math.nan),('clear',94.),('xyz',[0,0,3.01]),
                        ('axis',[0,0,0]),('axis',[1,0,0]),('clamps',[2,2,.9,2]),
                        ('locks',{}),('rails',[0.,0.,1.,1.]),('rails',[1.]),
                        ('xyz',[math.inf,0.,0.]),('rails',[1.,1.,1.,-.01])):
            self.assertTrue(immediate(dict(HEALTHY, **{field:v})), (field,v))
        self.assertIsNone(immediate(HEALTHY))

    def test_proof_ttl_boundary_and_acquisition_vs_receipt(self):
        for stamp, wanted in ((-17,[19]),(-18,[])):
            _,s = run_guard('P',packets=lambda g:[state(acq=stamp,rx=4),done(g)])
            self.assertEqual(starts(s),wanted)

    def test_no_motion_without_matching_done(self):
        for patch in (dict(id=dict(KEY,attempt=1)),dict(result='other'),dict(source='other'),
                      dict(acq=2,created=0),dict(value='ERROR')):
            g,s = run_guard(end=500,packets=lambda g:[state(),dict(done(g),**patch)])
            self.assertFalse(starts(s))
            self.assertTrue(g.abort)

    def test_delayed_same_attempt_state_rechecked_on_receipt(self):
        for t,expected in [(19,[]),(22,[19])]:
            _,s=run_guard('P',packets=lambda g:[state(),done(g),state(6,t,rev=2,valid=False)])
            self.assertEqual(starts(s),expected)
        g,s=run_guard('LIVE',packets=lambda g:[state(),done(g),state(6,22,rev=2,valid=False)],
                      transform=lambda t:None if 6<=t<25 else frame(t))
        self.assertEqual(starts(s),[36])
        self.assertEqual(actions(g,'dispatch')[0]['proof_acq'],36)

    def test_old_attempt_packets_and_duplicates(self):
        def packets(g):
            return [state(), done(g), dict(done(g),rx=6), dict(done(g),rx=23),
                    state(2,19,rev=999,valid=False,key=dict(KEY,attempt=1))]
        for p in ('P','LIVE'):
            g,s = run_guard(p,packets=packets)
            self.assertEqual(starts(s),[19])
            self.assertEqual(len(actions(g,'ignored_other_attempt')),1)
            self.assertEqual(sum(x['status']=='duplicate' for x in actions(g,'network')),2)

    def test_receipt_clock_mismatch_rejected(self):
        g = LiveGuard(KEY,'LIVE')
        with self.assertRaises(ValueError):
            g.update(2,frame(2),[state(rx=3)])

    def test_rewind_or_duplicate_ticks_latch_abort(self):
        for t in (20,21):
            g,_ = run_guard(end=21)
            self.assertEqual(g.update(t,frame(t),[])[0],'STOP')
            self.assertEqual(actions(g,'stop')[-1]['cause'],'clock_reversal')
            self.assertEqual(g.update(22,frame(22),[])[0],'STOP')

    def test_mid_motion_loss_pause_resume_no_double_dispatch(self):
        for fault in ('drop','rear'):
            def transform(t):
                f=frame(t)
                if 95<=t<111:
                    if fault=='drop':return None
                    f['sample']['rails'][2:]=[0.,0.]
                return f
            g,s=run_guard(end=145,transform=transform)
            self.assertEqual(starts(s),[19])
            self.assertEqual(s[94][0],'MOVE')
            self.assertTrue(all(s[t][0]=='HOLD' for t in range(95,111)))
            self.assertTrue(all(s[t][0]=='RECHECK' for t in range(111,122)))
            self.assertEqual(s[122],('MOVE','active',0))
            self.assertEqual(len(actions(g,'dispatch')),1)
            self.assertIsNone(g.paused_since)

    def test_local_non_mapping_fails_closed(self):
        for bad in [[], 5, 'bad']:
            _,s=run_guard(transform=lambda t:bad if t==19 else frame(t))
            self.assertEqual(s[19][0],'HOLD')
            self.assertEqual(starts(s),[31])

    def test_recovery_must_finish_before_480_tick_deadline(self):
        g,s=run_guard(end=610,transform=lambda t:None if 95<=t<564 else frame(t))
        self.assertEqual(s[574][0],'RECHECK')
        self.assertEqual(s[575][0],'STOP')
        self.assertTrue(g.abort)

    def test_mid_motion_timeout_is_latched_after_480_ticks(self):
        g,s=run_guard(end=650,transform=lambda t:None if 95<=t<580 else frame(t))
        self.assertEqual(starts(s),[19])
        self.assertEqual(s[574][0],'HOLD')
        self.assertTrue(all(s[t][0]=='STOP' for t in range(575,651)))
        self.assertEqual(actions(g,'stop'),[dict(t=575,event='stop',cause='mid_motion_timeout')])

    def test_repeated_mid_motion_missing_after_recovery(self):
        g,s=run_guard(end=730,transform=lambda t:None if 95<=t<120 or t>=200 else frame(t))
        self.assertEqual(starts(s),[19])
        self.assertEqual(s[131][0],'MOVE')
        self.assertEqual(actions(g,'stop')[0]['t'],680)
        self.assertTrue(g.abort)

if __name__ == '__main__':
    unittest.main(verbosity=2)
