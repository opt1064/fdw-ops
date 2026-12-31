"""Portable CPU-only integration check. No equipment or simulator imports.

    python -B experiments/formed_adaptive/test_adaptive_replay.py PATH_TO_REFERENCE_JSON

The reference is the original three-sheet formed_line_*.json passed to run.sh.
Uses recorded optical inputs, simulated event clocks and synthetic hold signals.
Its output does not count as a physical recording or independent production run.
"""
from contextlib import redirect_stdout
import argparse
import io
import json
import os
from pathlib import Path
import sys
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE.parent/'formed_auto'),str(HERE.parents[1])]
import audit_adaptive as audit
import adaptive_control as rc
import runtime12 as rt


class Log:
    def __init__(self):
        self.rows = []

    def event(self, event, **details):
        self.rows.append(dict(event=event,**details))


def dry_run(ref_path):
    ref = audit.read(ref_path)
    survey = ref['survey']
    d = rc.sc.build(ref)
    plan = rt.physical(d)
    report = {}
    controller = rc.Control(ref,d,report)
    fleet = rt.Fleet(survey,controller.route)
    parts = [f['part_id'] for f in d['forming']]
    scans = {o['tick']:o['decision'] for o in d['orders']}
    audit.require(len(scans)==len(d['orders'])==16,'scan clock mismatch')
    log = Log()
    # Hold probes only. Carrier trajectory continuity is checked separately
    # against the revised routes, without claiming plant feedback.
    pending = {'TUBE_06':dict(kind='jig',support_n=[1.]*4),'TUBE_10':dict(kind='pending')}
    w = dict(carriers=[[0.]*4,[0.]*4],tubes=pending,q_rad=[0.]*6)
    segments,frames = [],[]
    log.event('FORMING_STARTED',tick=-audit.old.ROLL,part=parts[0])
    with redirect_stdout(io.StringIO()):
        for tick in range(1,d['end']+1):
            controller.authorize(tick-1,log)
            for n in controller.segments(tick-1,plan):
                log.event('PHASE_STARTED',**plan[n])
                segments.append(n)
            controller.verify(tick,log,w,fleet,survey)
            blank = controller.forming(tick,parts,log)
            if blank:
                idx,frame = blank
                frames.append((tick,idx,frame))
                if frame==0:
                    log.event('FORMING_STARTED',tick=tick,part=parts[idx])
                if frame==220:
                    log.event('FORMING_FINISHED',tick=tick,part=parts[idx])
            if tick in scans:
                order = dict(scans[tick])
                gap = order.pop('gap_mm')
                controller.observe(order,gap,tick)
                log.event('RACK_SELECTED',**order)
            controller.detect(tick,log,w,fleet,survey)
    audit.require(sorted(segments)==list(range(len(plan))), 'missing or repeated work segment')
    audit.require(controller.route==plan and controller.issued==d['dispatches']
                  and len(controller.observed)==len(scans) and not controller.block,
                  'controller did not reach the revised final schedule')
    audit.require(report['recovery']==[dict(f,held_ticks=f['end']-f['begin']) for f in d['faults']],
                  'fault execution differs from forecast')
    final_fleet = rt.Fleet(survey,plan)
    audit.require(all(np.array_equal(fleet.tracks[n],final_fleet.tracks[n]) for n in ('A','B')),
                  'a route update was lost')
    expected = [(f['begin']+round(j*audit.old.ROLL/220),i,j)
                for i,f in enumerate(d['forming']) if i for j in range(221)]
    audit.require(frames==expected,'forming advanced early or was interrupted')
    grants=[x for x in log.rows if x['event']=='FORMING_GRANTED']
    updates=[x for x in log.rows if x['event']=='FORECAST_UPDATED']
    checks = audit.timing(d)
    audit.journal(log.rows,checks)
    history = audit.forecast_history(log.rows,report['forecast_updates'],checks)
    bids = audit.quote_checks(d,checks['faults']['battery']['begin'])
    release = audit.release_checks(d,log.rows,checks)
    passes = [(o['part_id'],o['attempt'],o['decision']['gap_mm'],o['decision']['verdict'],
               o['decision']['rack']) for o in d['orders']]
    _,steps,owners = audit.old.schedule(plan,passes,d['forming'],False)
    return dict(cpu_replay_passed=True,physical_recording_verified=False,
                scope='Reference camera profiles and synthetic hold probes. No physics.',
                reference_sha256=audit.digest(ref_path),steps=steps,segments=len(segments),
                grants=len(controller.issued),observations=len(controller.observed),
                incidents=len(controller.alerts),noninitial_rolling_samples=len(frames),
                forecast_updates=len(updates),forming_grants=len(grants),
                weld_ledger=audit.weld_occupancy(plan),forecast_history=history,vehicle_selection=bids,
                minimum_active_owners=int(owners[1:].min()),release=release)


class TestAdaptiveReplay(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('FDW_FORMED_REFERENCE'),'set FDW_FORMED_REFERENCE')
    def test_controller(self):
        self.assertTrue(dry_run(Path(os.environ['FDW_FORMED_REFERENCE']))['cpu_replay_passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    args = parser.parse_args()
    print(json.dumps(dry_run(args.reference),indent=2,allow_nan=False))
