"""Exercise the held sensor decoder against previously recorded acquisitions at all 45 locations."""
import json,gzip,sys,math
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'code'))
from handoffs import hold_channels,condition,read_sample

def compare(base):
    path,=base.glob('parallel_line_*.json')
    report=json.loads(path.read_bytes())
    names=['SHIPPING','SHIPPING2','REJECT','REWELD']
    assert set(names)==set(report['outputs'])
    phases=report['sequence']
    keys={s['end']:(i,s) for i,s in enumerate(phases) if condition(s)}
    assert len(keys)==45
    rows={}
    for tick,(i,s) in keys.items():
        with gzip.open(path.with_suffix('.ticks')/f'{i:04d}.jsonl.gz') as f:
            rows[tick]=[json.loads(line) for line in f][-31:]
    count=extra=0
    for line in (base/'gates.jsonl').read_text(encoding='utf8').splitlines():
        e=json.loads(line)
        t=e['t']
        _,s=keys[e['tick']]
        k=condition(s)
        a=e['actual']
        slot=report['cycles'][s['cycle']-1].get('slot')
        if t<=0:
            r=rows[e['tick']][30+t]
            c=r['cradle_n']
            other=[0.]*4
            loads=r['source_n']+(other if s['carrier']=='B' else c)+r['target_n']+r['clamp_n']+r['infeed_n']+sum([r['rack_n'][name] for name in names],[])+(c if s['carrier']=='B' else other)
            car=r['cradle_m']+[r['yaw_rad']]
        else:
            assert k in ('torch','inspection')
            loads=[0.]*40
            p=0 if k=='torch' else 8
            loads[p:p+4]=a['rails']
            loads[12:16]=a['clamps']
            car=None
            extra+=1
        ch=hold_channels(s,loads,names,car,slot)
        m,z=read_sample(s,dict(center_m=a['xyz'],axis=a['axis'],pads_n=a['pads'],gripper_xyz_m=a['gripper_xyz_m'],locks=a['locks'],**ch),report)
        assert m==e['truth'] and z==a,(e['tick'],e['t'],k)
        count+=1
    assert count==45*31+report['revalidation']['held']
    print(base,'matched',count,'observations including',extra,'reconstructed hold vectors')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    for f in sys.argv[1:]:compare(Path(f))
