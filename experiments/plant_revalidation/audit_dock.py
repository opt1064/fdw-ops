"""Check a short post-comparison AMR admission probe. It cannot earn production credit."""
import sys,math,json,gzip
from pathlib import Path
if not __debug__:raise RuntimeError('assertions required')
base=Path(sys.argv[1])
path,=base.glob('parallel_line_*.json')
m=json.loads(path.read_bytes())
assert m['status']=='PASSED_DOCK_CHECK_ONLY' and m['errors']==[] and m['occupancy']=={}
r=[json.loads(z) for z in (base/'gates.jsonl').read_text(encoding='utf8').splitlines()]
assert [e['t'] for e in r]==list(range(-30,181))
assert all(e['tick']==5196 and e['wall']==5196+e['t'] and e['key']=='TUBE_01/1/SUPPLY/SUPPLY_DOCK/5196' for e in r)
for e in r:
    t=e['t']
    assert e['state']==('READY' if t<0 else 'HOLD' if t<180 else 'GO') and not e['arc']
    if t>=0:
        assert r[30]['cmd']==e['cmd'] and r[30]['cmd2']==e['cmd2']
    if -7<=t<=168:
        assert e['packets']==[]
    else:
        packet,=e['packets']
        assert packet['id']==e['key'] and packet['rx']==packet['acq']==t and packet['source']=='fixture'
        assert all(packet[k]==v for k,v in e['truth'].items())
    a=e['actual']
    assert e['truth']['front']==sum(a['rails'][:2]) and e['truth']['rear']==sum(a['rails'][2:])
    assert min(e['truth']['front'],e['truth']['rear'])>=.01 and max(a['pads'])<=.01
    assert math.dist(a['xyz'],a['ref'])<=.003 and e['truth']['tilt']<=1
    if t>=169:assert e['streak']==t-168
raw=list(map(json.loads,gzip.open(path.with_suffix('.world.gz'))))
assert len(raw)==5256 and all(z['step']==i for i,z in enumerate(raw,1))
q=raw[5195]['q_rad']
movement=next(z['step']-5196 for z in raw[5196:] if max(abs(x-y)for x,y in zip(q,z['q_rad']))>.0001)
assert m['dock_check']['physics_ticks']==5436 and m['dock_check']['first_60_tcp_mm']>.1
unique=len(set(tuple(z['actual']['rails']) for z in r[30:]))
assert unique>1
print(json.dumps(dict(verified=True,key=r[0]['key'],production_batch=False,dropped=176,held_ticks=180,
    go_step=r[-1]['wall'],unique_rail_vectors_while_waiting_or_resuming=unique,
    hold_peak_tcp_mm=1000*max(math.dist(z['tcp_m'],r[30]['tcp_m'])for z in r[30:]),
    first_joint_change_gt_0_1_mrad_ticks_after_go=movement,**m['dock_check']),indent=2))
