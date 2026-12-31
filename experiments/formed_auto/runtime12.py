"""Couple the measured camera stream to the two-carrier controller."""
from collections import Counter, defaultdict
import math
import numpy as np
import dispatch
from fdw_sim.visualization import auto_fleet, parallel_fleet as traffic, line_supply as single


class WaitingForCamera(Exception):
    pass


class Live(dispatch.Continuous):
    def observe(self, job):
        if (job.part, job.attempt) not in self.observed:
            raise WaitingForCamera
        super().observe(job)


class Controller:
    """Reconstruct only the committed prefix using completed live scans.
    A different route needs a new clearance audit before any motion.
    """
    def __init__(self, ref, d, report):
        self.d = d
        self.ref = {'sequence': ref['sequence']}
        self.issued = report['authorizations'] = []
        self.scans = report['observations'] = []
        self.observed = {}
        self.by_tick = defaultdict(list)
        for row in d['dispatches']:
            self.by_tick[row['tick']].append(row)
        self.refresh()

    def refresh(self):
        c = Live(self.ref, self.d['n'], dispatch.auto_line.Policy(dispatch.CREDIT,dispatch.BALANCE), self.observed)
        try:
            c.schedule()
        except WaitingForCamera:
            pass
        if len(c.orders) != len(self.observed) or any(r['source'] != 'observed' for r in c.orders):
            raise ValueError('missing camera evidence')
        self.ready = c.dispatches

    def observe(self, order, gap, tick):
        key = order['part_id'],order['attempt']
        expected = self.d['orders'][len(self.observed)]
        if (key in self.observed or key != (expected['part_id'], expected['attempt'])
                or tick != expected['tick'] or order['verdict'] != expected['decision']['verdict']):
            raise ValueError('observation outside pre-audited route, stop before new dispatch')
        self.observed[key] = dict(order,gap_mm=gap)
        self.refresh()
        self.scans.append(dict(tick=tick, **self.observed[key]))

    def authorize(self, tick, log):
        for row in self.by_tick.get(tick, ()):
            matching = [r for r in self.ready if r == row]
            if len(matching) != 1 or row in self.issued:
                raise ValueError(f'unconfirmed allocation {row}')
            self.issued.append(matching[0])
            log.event('DISPATCH', observed_count=len(self.observed), dispatch=row, tick=tick)
            print('DISPATCH', tick, row['carrier'], row['kind'], row['part_id'], row['reason'], flush=True)

    def finish(self, cycles, occupancy, archived):
        if self.issued != self.d['dispatches'] or len(cycles)!=len(self.observed):
            raise ValueError('missing scan or dispatch')
        final = dict(archived)
        for k,p in occupancy.items():
            if p in final: raise ValueError('duplicate rack')
            final[p] = k
        for c in cycles:
            key = c['part_id'], c['attempt']
            if (not all(c.get(k) for k in ('loading','coupling','welding','delivery','scan','sorting'))
                or c['pipe_path'] != '/World/'+key[0] or not c['scan']['valid']
                or bool(c.get('supply')) != (key[1]==1)
                or bool(c['welding']['retained_original_bead']) != (key[1]==2)):
                raise ValueError(f'missing evidence {key}')
            if c['slot']=='REWELD':
                if not c.get('rework_pickup') or (key[0],2) not in self.observed:
                    raise ValueError('lost repair')
            elif final.get(key[0]) != c['decision']['rack']:
                raise ValueError('lost terminal output')
        counts = Counter(final.values())
        if len(final)!=self.d['n'] or counts['REJECT']+counts['SHIPPING'] != self.d['n']:
            raise ValueError('unresolved work')
        return dict(completed=len(final),passed=counts['SHIPPING'],failed=counts['REJECT'],
                    inspections=len(cycles),reworks=len(cycles)-len(final),terminal=final)


def physical(d):
    seq = [dict(s) for s in d['sequence']]
    departures = {s['cycle']:s['begin'] for s in seq if s['phase']=='TRANSPORT'}
    for s in seq:
        if s['group']=='DELIVER' and s['phase']=='AMR_CLEAR' and s['end']<departures[s['cycle']]:
            # Continue to check both payload supports while waiting for the crossing.
            s['motion_end'],s['end'] = s['end'],departures[s['cycle']]
    return seq


class Fleet(traffic.Fleet):
    def __init__(self, survey, plan):
        super().__init__(survey)
        routes,_ = auto_fleet._static(self,survey)
        profiles = {k:np.array([leg.sample(i/120.) for leg in legs
                                for i in range(1,1+round(leg.duration*120))]) for k,legs in routes.items()}
        self.tracks = {}
        for name,pose in [('A',(*single.SOURCE_XY,0.)),('B',traffic.BERTH)]:
            t = self.tracks[name] = np.empty((1+max(s['end'] for s in plan),3))
            cursor, returning = 0,False
            for s in plan:
                if s['carrier']!=name: continue
                a,b,key = s['begin'],s['end'],s['phase']
                if a<cursor: raise ValueError('overlapping carrier duties')
                t[cursor:a+1]=pose
                if key=='BACK_LOADED':
                    key = 'ENTER_WELD' if returning else 'RETURN_TO_BAY'
                    returning = not returning
                if key in routes:
                    if pose != routes[key][0].start: raise ValueError('carrier discontinuity')
                    t[a+1:b+1]=profiles[key]
                    pose=routes[key][-1].end
                else:
                    if pose!=auto_fleet._station(s['group'],key): raise ValueError('wrong dock')
                    t[a+1:b+1]=pose
                cursor=b
            t[cursor:]=pose

    def sample_b(self,t):
        return self.tracks['B'][round(t*120)]


def index(mobile,u):
    low=single.fork_center(mobile,'SUPPLY_DOCK',1.)
    high=single.fork_center(mobile,'INFEED_SETTLE',0.)
    return low+(high-low)*single._ease(u/.94)


def check_fork(measured, expected):
    if not math.dist(measured,expected)<=.001:
        raise ValueError('single infeed tracking')
