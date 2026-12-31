"""One physical fork bank, a shared forming tool, and a finite-capacity staged lane."""
from fdw_sim.visualization import parallel_line, parallel_fleet
from fdw_sim.visualization import parallel_metrics
import math

HZ=120
WINDOWS=((-3312,0),(14520,17832),(37020,40332))
FEED3=41412
def empty(s):
    return s["group"]=="INDEX" or parallel_line.vacant(s)

def arrange(fleet,route):
    plan=parallel_line.plan(fleet,route)
    # Index only the unused empty fork. Form above the dock before releasing
    # anything to that fork. Recover the delay from the existing staging dwell.
    for item,begin in ((2,13560),(3,35772)):
        index,=[s for s in plan if s["cycle"]==item and s["group"]=="INDEX"]
        index.update(begin=begin,end=begin+600)
    feed=fleet.feeds[2]
    supply=[s for s in plan if s["cycle"]==3 and s['group']=='SUPPLY']
    lag=FEED3-supply[0]['begin']
    if not 0<lag<(feed.hold_end-feed.hold_start)*HZ:
        raise ValueError("insufficient dock slack")
    for s in supply:
        if s['phase']=='SUPPLY_DOCK':break
        s['begin']+=lag
        if s['phase']!='SUPPLY_TRANSPORT':s['end']+=lag
    feed.duration=round(feed.duration-lag/HZ,1)
    feed.durations['SUPPLY_TRANSPORT']=feed.duration
    feed.hold_end=round(feed.hold_end-lag/HZ,1)
    begin,back,vehicle=fleet.drive_windows[1]
    assert vehicle is feed
    fleet.drive_windows[1]=(round(begin+lag/HZ,1),back,vehicle)
    fleet.staging=(round(fleet.staging[0]+lag/HZ,1),fleet.staging[1])
    fleet.audit.update(staging_window_s=fleet.staging,staging_wait_s=round(fleet.staging[1]-fleet.staging[0],1))
    for i,(a,b) in enumerate(WINDOWS):
        start=next(x['begin'] for x in plan if x['cycle']==i+1 and x['group']=='SUPPLY')
        if start<b or (i and not any(x['group']=='INDEX' and x['cycle']==i+1 and x['end']<a for x in plan)):
            raise ValueError("stock before forming")
    return sorted(plan,key=lambda s:s['begin'])

def summary(plan,fleet,cycles):
    segments=[]
    for s in plan:
        if s['part_id']=='TUBE_03' and s['phase']=='SUPPLY_TRANSPORT':
            a,b=[round(t*HZ) for t in fleet.staging]
            if not s['begin']<a<b<s['end']:raise ValueError('invalid staging buffer')
            segments.extend((dict(s,end=a),dict(s,begin=a,end=b,phase='STAGED'),dict(s,begin=b,phase='FINAL_APPROACH')))
        else:segments.append(s)
    stats=parallel_metrics.analyze(segments,cycles)
    # Parallel base metrics treat raw stock as available at zero. Do not
    # interpret programmed plate release and forming intervals as queue time.
    return {k:stats[k] for k in ['duration_s','completed','passed','failed','reworks','inspections','first_pass_yield','final_yield','resources']}

def simulation(pipe, disabled):
    import numpy as np
    idx=np.zeros(1,np.uint32)
    pipe.set_disable_simulations(np.array([[int(disabled)]],np.uint8),idx)
    if int(pipe.get_disable_simulations()[0,0])!=int(disabled):
        raise RuntimeError('incorrect activation flag')
    if not disabled:
        pipe.wake_up(idx)

def release(pipe,center,meters):
    import numpy as np
    if int(pipe.get_disable_simulations()[0,0])!=1:
        raise RuntimeError('attempt to reset a live shell')
    idx=np.zeros(1,np.uint32)
    # The reserved rigid body has never been simulated in this line.
    # Register it exactly once to the released material frame.
    pipe.set_transforms(np.asarray([[*(center/meters),0,0,0,1]],np.float32),idx)
    simulation(pipe,False)
    p=pipe.get_transforms()[0]
    if math.dist(p[:3]*meters,center)>1.e-6 or abs(abs(p[6])-1)>1.e-7:
        raise RuntimeError('solver and live shell frames differ')
    if np.linalg.norm(pipe.get_velocities()[0])>1.e-5:
        raise RuntimeError('nonzero injection velocity')
    return p.copy()
