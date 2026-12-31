"""Use the same loaded return legs in the physical fleet and the route audit."""
import numpy as np
import buffer_fleet as auto_fleet
from fdw_sim.visualization import parallel_fleet as traffic, line_supply as single
from runtime12 import Controller, physical, index, check_fork, WaitingForCamera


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
