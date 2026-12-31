"""Early FDW layout, in the translated FANUC base frame of the physical line.

Only the layout is composed here. The new feeder, workpieces, FANUC cells,
clamps, camera, tools and AMRs retain their original live USD prims.
"""
from fdw_sim.visualization.scene_builder import (
    CELL_SIGNAL_COLORS, FORMING_GATE_WIDTH_M, WORKSHOP_BOUNDS,
    WORKSHOP_ZONES, SceneBuilder, SceneConfig,
)
from fdw_sim.visualization.pipe_fixture import PIPE_BASE_XYZ_M

ROOT = '/World/FDW'
EYE = (-6.26, -24., 31.8)
AIM = (-6.26, -3.89, .99)
FOCAL_MM = 17.4


class StaticShop(SceneBuilder):
    def add_robot_linear_unit(self, *args, **kwargs):
        # Keep the original track and pedestal. Do not start a third
        # articulation or resolve a remote robot USD in the production scene.
        return super().add_robot_linear_unit(*args, **dict(kwargs, attach_robot_asset=None))


def install(stage):
    """Use instead of workshop.context, before first render or World.reset()."""
    from pxr import Usd, UsdGeom, UsdPhysics, Gf

    if (stage.GetPrimAtPath(ROOT) or stage.GetPrimAtPath('/World/PlantBackdrop')
            or UsdGeom.GetStageUpAxis(stage) != 'Z'
            or abs(UsdGeom.GetStageMetersPerUnit(stage)-1.) > 1.e-7):
        raise ValueError('expected a fresh metre Z-up line with no backdrop')
    shop = StaticShop(SceneConfig(root_prim_path=ROOT, add_default_lighting=False))
    if shop._stage != stage:
        raise ValueError('active stage mismatch')
    shift = tuple(-x for x in PIPE_BASE_XYZ_M)
    shop._set_translate(ROOT, shift)
    # Cover the far west area beyond the physical line's visible ground.
    shop.add_ground_plane(size=56., center=(18.05, 6.2, -.004))
    shop.add_factory_walls()
    x0, _, width, *_ = WORKSHOP_ZONES['forming_cell']
    center, radius = x0+width/2, FORMING_GATE_WIDTH_M/2+.5
    shop.add_structural_pillars(skip_x_ranges=[(center-radius, center+radius)])

    # The bridge is parked over storage, not across the live carrier aisle.
    crane = shop.add_overhead_crane(bridge_x=8.)
    wire = UsdGeom.Cylinder.Get(stage, crane+'/Wire_Cable')
    xyz = wire.GetPrim().GetAttribute('xformOp:translate').Get()
    length = wire.GetHeightAttr().Get()
    # Raise the hook clear of the 2.2 m shelving. Keep the drum end fixed.
    lift = .95
    wire.GetHeightAttr().Set(length-lift)
    shop._set_translate(crane+'/Wire_Cable', (xyz[0], xyz[1], xyz[2]+lift/2))
    shop._set_translate(crane+'/Hook', (xyz[0], xyz[1], xyz[2]-length/2+lift))

    shop.add_workshop_layout()
    # Original zone tiles have a 2 cm thickness. Flush finish so the live
    # inbound/outbound dashes at 1 mm remain visible at the true ground plane.
    for name, (x, y, w, d, *_) in WORKSHOP_ZONES.items():
        path = ROOT+'/Zones/'+name
        z = .00032 if name in ('amr_charge','server_room') else .00012
        shop._set_scale(path,(w/2,d/2,.00008))
        shop._set_translate(path,(x+w/2,y+d/2,z))

    # The old ~10.3,6.2 material bench would intersect two shelving rows.
    # Place the passive storage workbench at the north end of those rows.
    shop.add_cell_workbench('MATERIAL_CELL_01', position=(10.3,9.15,0.), size=(1.8,1.8,.8))
    shop.add_smart_rack('MATERIAL_CELL_01', capacity=8)
    signals = [shop.add_signal_tower('MATERIAL_CELL_01',CELL_SIGNAL_COLORS['material'])]
    # Use the original plus-X, plus-Y corner rule on both *existing* benches.
    # Inspection is rotated +90 deg; its local (+X,-Y) is world (+X,+Y).
    for name, path in [('welding','/World/Station/Cells/Weld'),('inspection','/World/InspectionBench')]:
        if not stage.GetPrimAtPath(path+'/Workbench'):
            raise ValueError('missing live bench '+path)
        shop._cell_prims[name] = path
        signal = shop.add_signal_tower(name,CELL_SIGNAL_COLORS[name])
        if name=='inspection':
            shop._set_translate(signal, (.8,-.8,.8))
        signals.append(signal)

    # Same light normalization as the physical reference, no new light rigs.
    for prim in stage.Traverse():
        if prim.GetTypeName()=='DistantLight':
            key = str(prim.GetPath()).startswith('/World/Station/')
            prim.GetAttribute('inputs:intensity').Set(1050. if key else 0.)
            if key:
                UsdGeom.Xformable(prim).AddRotateXYZOp().Set(Gf.Vec3d(23.,-19.,8.))
                prim.GetAttribute('inputs:angle').Set(10.)
    roots = [ROOT]+signals[1:]
    visuals = 0
    for root in roots:
        for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError('background must remain visual only '+str(p.GetPath()))
            visuals += int(p.IsA(UsdGeom.Gprim))
    cache = UsdGeom.XformCache()
    corners = {p:list(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p)).ExtractTranslation()) for p in signals}
    return dict(root=ROOT, layout='SceneBuilder.add_workshop_layout / FDW layout 1',
                bounds_m=list(WORKSHOP_BOUNDS), translation_m=list(shift),
                static_visual_prims=visuals, added_colliders=0, signal_bases_stage_m=corners,
                material_bench_m=[10.3,9.15,0.], crane_bridge_x_m=8., hook_lift_m=lift,
                note='Passive south forming and CNC displays. Active roll former at the live feed fork. '
                     'Charging stations and storage are visual only. Linear unit without KUKA.')
