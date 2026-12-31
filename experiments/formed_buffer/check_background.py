"""Rebuild the early workshop in OpenUSD and test the AMR route library offline.

Run python -B experiments/formed_buffer/check_background.py --output background.json
from the FDW checkout. An extracted package also works with the checkout on
PYTHONPATH. No Isaac application, device commands or recorded outcome needed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import platform
import sys
import types
from unittest.mock import patch

from pxr import Gf, Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import early_workshop as layout
from fdw_sim.cells.material.traffic import StaticObstacle, blocked_obstacle_ids
import buffer_fleet as auto_fleet
from fdw_sim.visualization import parallel_fleet, scene_builder
from fdw_sim.visualization.inspection_bench import build_inspection_bench
from fdw_sim.visualization.navigation_geometry import extract_static_navigation_map

SURVEY = HERE.parent / 'formed_parallel' / 'inputs' / 'survey.json'
EPS = 1.e-5
ORIGIN = (24.31, 10.10, .85)
BENCHES = ['/World/FDW/Cells/MATERIAL_CELL_01', '/World/Station/Cells/Weld',
           '/World/InspectionBench']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rebuild():
    # Only replace the stage accessor in SceneBuilder. All authoring, hierarchy,
    # bounds, transforms and geometry queries use the actual pxr implementation.
    stage = Usd.Stage.CreateInMemory()
    omni = types.ModuleType('omni')
    omni.usd = types.ModuleType('omni.usd')
    omni.usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: stage)
    with patch.dict(sys.modules, {'omni': omni, 'omni.usd': omni.usd}):
        config = scene_builder.SceneConfig(root_prim_path='/World/Station')
        bench = scene_builder.SceneBuilder(config)
        bench.add_ground_plane(size=38., center=(0., -2., -.85))
        bench.add_cell_workbench('Weld', position=(.79,.65,-.85), size=(1.8,1.8,.8),
                                 color=(.047,.063,.080))
        build_inspection_bench(stage, ORIGIN, None)
        original = {p.GetPath() for p in stage.Traverse()}
        metadata = layout.install(stage)
    added = [p for p in stage.Traverse() if p.GetPath() not in original]
    for p in added:
        require(not p.HasAPI(UsdPhysics.CollisionAPI) and not p.HasAPI(UsdPhysics.RigidBodyAPI)
                and not p.IsA(UsdPhysics.Joint), 'non-static display '+str(p.GetPath()))
        require(not p.GetPrimIndex().localErrors and not p.HasAuthoredReferences()
                and not p.HasAuthoredPayloads(), 'unexpected composition '+str(p.GetPath()))
    count = sum(p.IsA(UsdGeom.Gprim) for p in added)
    require(count == metadata['static_visual_prims'] == 625, 'incomplete workshop details')
    return stage, metadata


def fixtures(stage):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
                              useExtentsHint=False)

    def bounds(path):
        prim = stage.GetPrimAtPath(path)
        require(prim and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible,
                'missing or hidden fixture '+path)
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        require(not box.IsEmpty(), 'empty fixture '+path)
        return [q+Gf.Vec3d(*ORIGIN) for q in (box.GetMin(), box.GetMax())]

    towers, extra = {}, []
    for base in BENCHES:
        _, edge = bounds(base+'/Workbench')
        tower = base+'/SignalTower'
        a, b = bounds(tower+'/Pole')
        center = (a+b)*.5
        foot = [center[0], center[1], a[2]]
        require(math.dist(foot, (edge[0]-.10, edge[1]-.10, edge[2])) < EPS,
                'pole is not on bench corner '+base)
        top = b[2]
        for i, name in enumerate(('Lens_Off2','Lens_Off1','Lens_Active')):
            lower, upper = bounds(tower+'/'+name)
            require(abs(lower[2]-top-(.01 if i else 0.)) < EPS
                    and math.dist(((lower+upper)*.5)[:2], center[:2]) < EPS,
                    'misaligned signal light '+tower)
            top = upper[2]
        towers[tower] = dict(foot_m=foot, top_z_m=top)
        if base != BENCHES[0]:
            # These added towers live outside /World/FDW at the existing benches.
            lo, hi = bounds(tower)
            extra.append(StaticObstacle(tower,lo[0],hi[0],lo[1],hi[1]))
    hook, _ = bounds('/World/FDW/Environment/OverheadCrane/Hook')
    _, shelf = bounds('/World/FDW/Layout/MaterialRack_2')
    lower, _ = bounds(BENCHES[0])
    gap = hook[2]-shelf[2]
    require(gap > .2 and lower[1] > shelf[1], 'shelving intersects crane or bench')
    return towers, gap, extra


def point_edge(p, u, v):
    dx, dy = v[0]-u[0], v[1]-u[1]
    size = dx*dx+dy*dy
    t = 0. if not size else min(1., max(0., ((p[0]-u[0])*dx+(p[1]-u[1])*dy)/size))
    return math.hypot(p[0]-u[0]-t*dx, p[1]-u[1]-t*dy)


def clearance(a, b, o):
    # Independent Euclidean witness for each segment. Reject intersections
    # directly before measuring distances to endpoints and corners. Stationary
    # turns use the same enclosing disk as translations.
    t0, t1 = 0., 1.
    for p, q, lo, hi in [(a[0],b[0],o.xmin,o.xmax), (a[1],b[1],o.ymin,o.ymax)]:
        if p == q:
            if not lo <= p <= hi:
                break
        else:
            l, h = sorted(((lo-p)/(q-p), (hi-p)/(q-p)))
            t0, t1 = max(l,t0), min(h,t1)
            if t0 > t1:
                break
    else:
        return 0.
    distances = [math.hypot(max(0.,o.xmin-x,x-o.xmax), max(0.,o.ymin-y,y-o.ymax))
                 for x,y in (a,b)]
    distances.extend(point_edge((x,y),a,b) for x in (o.xmin,o.xmax) for y in (o.ymin,o.ymax))
    return min(distances)


def check_routes(stage, survey, extra):
    nav = extract_static_navigation_map(stage, robot_height_m=survey['height'])
    require(math.isclose(nav.floor_height_m,-ORIGIN[2]) and len(nav.obstacles)==36,
            'unexpected background map')
    boundary = [(x+ORIGIN[0],y+ORIGIN[1]) for x,y in nav.boundary_polygon]
    require(len(boundary)==4 and all(math.dist(a,b)<EPS for a,b in
            zip(boundary,survey['navigation']['boundary_polygon'],strict=True)),
            'incorrect floor registration')
    origin_x, origin_y, _ = ORIGIN
    obstacles = [StaticObstacle(o.obstacle_id, o.xmin+origin_x, o.xmax+origin_x,
                                o.ymin+origin_y, o.ymax+origin_y) for o in nav.obstacles]
    obstacles.extend(extra)
    reference = {o['obstacle_id']:o for o in survey['navigation']['obstacles']}
    for o in obstacles[:36]:
        if o.obstacle_id.startswith(BENCHES[0]+'/'):
            continue
        r = reference[o.obstacle_id]
        require(all(abs(getattr(o,k)-r[k])<EPS for k in ('xmin','xmax','ymin','ymax')),
                'unexpected background footprint change '+o.obstacle_id)
    routes, _ = auto_fleet._static(parallel_fleet.Fleet(survey), survey)
    radius = survey['radius']
    margin = radius + survey['clearance']
    inflated = [o.inflated(margin) for o in obstacles]
    checks = []
    for name, legs in routes.items():
        for i, leg in enumerate(legs):
            a, b = leg.start[:2], leg.end[:2]
            blockers = blocked_obstacle_ids(a, b, inflated, convex_boundary=boundary,
                                             boundary_margin=margin)
            require(not blockers, f'{name} leg {i} intersects {blockers}')
            distance, obstacle = min((clearance(a,b,o),o.obstacle_id) for o in obstacles)
            require(distance > margin, f'{name} leg {i} failed metric clearance')
            checks.append(dict(route=name,index=i,start_xy_m=a,end_xy_m=b,turn=a==b,
                               nearest=obstacle,center_distance_m=distance,
                               envelope_gap_m=distance-radius,margin_remaining_m=distance-margin))
    require(len(routes)==8 and len(checks)==39, 'missing AMR route or route leg')
    return dict(route_count=len(routes),leg_count=len(checks),
                stationary_turns=sum(r['turn'] for r in checks),swept_radius_m=radius,
                required_clearance_m=survey['clearance'],inflation_m=margin,
                height_m=survey['height'],boundary_xy_m=boundary,
                background_obstacles=len(nav.obstacles),additional_towers=len(extra),
                envelopes=[vars(o) for o in obstacles],
                min_gap_m=min(r['envelope_gap_m'] for r in checks),
                min_excess_m=min(r['margin_remaining_m'] for r in checks),legs=checks)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    stage, metadata = rebuild()
    towers, gap, extra = fixtures(stage)
    checks = check_routes(stage, json.loads(SURVEY.read_bytes()), extra)
    files = (Path(__file__), SURVEY, Path(layout.__file__), Path(scene_builder.__file__),
             Path(auto_fleet.__file__), Path(parallel_fleet.__file__))
    result = dict(verified=True, scope='Offline OpenUSD reconstruction of the static background, '
                  'its two additional bench signals and all route segments. The original survey '
                  'also checks active cell envelopes. No dynamic vehicle interactions, articulated '
                  'robot contacts, rendered image coverage or physical safety are verified here.',
                  python=platform.python_version(),openusd=list(Usd.GetVersion()),
                  sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  authoring=metadata,signal_towers=towers,hook_above_shelf_m=gap,**checks)
    data = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.write_bytes(data.encode('utf-8'))
    else:
        print(data,end='')


if __name__=='__main__':
    main()
