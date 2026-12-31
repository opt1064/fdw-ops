"""Audit from an unaltered Isaac output directory. Write only to a new output path."""
import argparse
import json
import sys
from pathlib import Path
from handoff_audit import check_handoffs, read_groups
from oracle import BARRIERS,HZ,NOMINAL,LAYOUT,PLAN,HERE,audit_windows,sha,require
from line_evidence import complete,frames,write_csv


def audit(folder,out,*,partial=False,baseline=False,clean=False,check_rgb=True,check_world=True):
    folder=Path(folder)
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    summary=dict(status='NOT_VERIFIED',planned=len(BARRIERS),python=sys.version,
                 code={f.name:sha(f) for f in sorted(HERE.glob('*.py'))},
                 plan_hash=sha(HERE/'layout.json'),archived=baseline,partial=partial,clean=clean)
    try:
        candidates=list(folder.glob('parallel_line_*.ticks'))
        if not candidates and partial:
            stem=None
        else:
            require(len(candidates)==1,'expected exactly one parallel_line_*.ticks directory')
            stem=candidates[0].with_suffix('.json')
        if baseline:
            require(not partial and sha(stem)==LAYOUT['sha256'],'wrong reference or incomplete archived run')
        groups={} if baseline else read_groups(folder/'gates.jsonl',partial)
        windows=audit_windows(stem,out,partial) if stem else {}
        rows=check_handoffs(stem,groups,windows,partial,baseline,clean)
        write_csv(out/'handoffs.csv',rows)
        write_csv(out/'disturbances.csv',[r for r in rows if r.get('fault') in ('delay','noise','drop','combined')])
        seen=[r for r in rows if r['state']!='missing']
        done=[r for r in seen if r.get('go_step') is not None]
        active=[r for r in done if r.get('policy')]
        conditions=set(r['policy'] for r in active)
        require(len(conditions)<=1,'mixed policy run')
        summary.update(process_clock_hz=HZ,scheduled_ticks=NOMINAL,
                       policy=next(iter(conditions),None),
                       packet_windows=len(groups),nominal_windows=len(windows),
                       incomplete_or_absent=len(rows)-len(done),admissions=len(done),
                       actuator_or_image_onsets=sum(r.get('measured_after_go_ticks') is not None for r in done),
                       sampled_physical_failures=sum(r.get('physical_violations',0) for r in seen),
                       held_windows=sum(r.get('held_observed',0)>0 for r in seen),
                       observed_extra_ticks=sum(r.get('held_observed',0) for r in seen),
                       measured_onset_support_failures=sum(r.get('at_motion_support_ok') is False for r in seen),
                       onset_support_denominator=sum(r.get('at_motion_support_ok') is not None for r in seen),
                       peak_hold_tcp_mm=max((r['peak_hold_tcp_mm'] for r in seen if 'peak_hold_tcp_mm' in r),default=None),
                       physical_windows_ok=sum(r['physical_violations']==0 for r in seen),
                       maximum_error_mm=max((r['max_error_mm'] for r in seen),default=None),
                       maximum_tilt_deg=max((r['max_tilt_deg'] for r in seen),default=None),
                       minimum_front_N=min((r['min_front_n'] for r in seen),default=None),
                       minimum_rear_N=min((r['min_rear_n'] for r in seen),default=None),
                       corrupted_conditions=sum(r.get('fault') not in (None,'clean') for r in seen),
                       observed_gate_samples=sum(r.get('rows',0)for r in seen))
        if active:
            for prefix in ('actual','shadow_P'):
                summary[prefix]=dict(eligible_at_admission=sum(r.get(prefix+'_evidence_ok') is True for r in active),
                                     evidence_deficient=sum(r.get(prefix+'_evidence_ok') is False for r in active),
                                     physically_invalid=sum(r.get(prefix+'_physical_ok') is False for r in active),
                                     authorized=sum(r.get(prefix+'_evidence_ok') is not None for r in active))
        if partial:
            if not baseline:
                summary.update(frames(folder,rows,None,partial=True))
            summary['status']='PARTIAL_ONLY'
        else:
            with_report,products,resources=complete(folder,stem,windows,rows,baseline,check_rgb,check_world)
            summary.update(with_report)
            write_csv(out/'attempts.csv',products)
            write_csv(out/'resource_utilization.csv',resources)
            summary['status']='INTEGRITY_CHECKED' if check_rgb and check_world else 'LIMITED_CHECKS'
        inputs=([folder/'gates.jsonl',folder/'plant.json',folder/'frames.csv'] if not baseline else [])+(
            [stem,stem.with_suffix('.events.jsonl'),stem.with_suffix('.world.gz')] if stem else [])
        if stem:
            inputs+=sorted(stem.with_suffix('.ticks').glob('*.jsonl.gz'))
        with (out/'inputs.sha256').open('x',encoding='utf8',newline='\n') as f:
            for p in inputs:
                if p.is_file():
                    f.write(sha(p)+'  '+p.relative_to(folder).as_posix()+'\n')
    except Exception as exc:
        summary.update(status='NOT_VERIFIED',error=repr(exc))
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n',
                                         encoding='utf8',newline='\n')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,required=True,help='New output directory')
    parser.add_argument('--partial',action='store_true',help='Only check a prefix. Never certifies completion.')
    parser.add_argument('--archive',action='store_true',help='Strictly the frozen 8265e00 historical physical reference')
    parser.add_argument('--clean',action='store_true',help='New physical trial run without injected sensor perturbations')
    parser.add_argument('--skip-rgb',action='store_true',help='Metadata only. Does not verify pixels.')
    parser.add_argument('--skip-world',action='store_true',help='Skip the nominal .world.gz time-series cross-check')
    args=parser.parse_args()
    result=audit(args.folder,args.out,partial=args.partial,baseline=args.archive,clean=args.clean,
                 check_rgb=not args.skip_rgb,check_world=not args.skip_world)
    print(json.dumps({k:v for k,v in result.items() if k not in ('python','code')},indent=1))
