"""Read-only mechanics audit of one completed symmetric roll forming trace.

Usage: python tests/audit_bend.py /path/to/output

Consumes bend.json. No solver imports, no optimisation and no frame data.
Coordinates are mm, forces N and section moments N mm. The equivalent section
yield moment is the rectangular plastic moment used by the reduced model.
This is an independent reconstruction of a discrete model, not validation
against material tests, a shell FE solution or measured machine loads.
"""
import hashlib
import json
import math
import sys
from itertools import groupby
from pathlib import Path

import numpy as np


def require(test, reason):
    if not test:
        raise ValueError(reason)


def check(recorded, reconstructed, reason, atol=1.e-7):
    require(np.shape(recorded) == np.shape(reconstructed)
            and np.allclose(recorded, reconstructed, rtol=1.e-10, atol=atol), reason)


def maxabs(x):
    return float(np.max(np.abs(x)))


def cut_moments(xy, nodal_forces):
    """Outboard loads about each hinge from resultant and moment about origin."""
    def cross(a, b):
        return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]

    def backward(a):
        return np.cumsum(a[:, ::-1], axis=1)[:, ::-1]

    moment = backward(cross(xy, nodal_forces))
    return moment - cross(xy, backward(nodal_forces))


def material(curvature, rigidity, yield_moment, hardening):
    """Rebuild plastic flow using the inverse of the section stress-strain law."""
    plastic = np.zeros_like(curvature)
    accumulated = np.zeros_like(curvature)
    for i, k in enumerate(curvature):
        # At i == 0 the last row is still the virgin state.
        old, old_abs = plastic[i-1], accumulated[i-1]
        elastic_limit = (yield_moment + hardening*old_abs)/rigidity
        delta = k-old
        excess = delta - np.clip(delta, -elastic_limit, elastic_limit)
        correction = excess/(1.+hardening/rigidity)
        plastic[i] = old+correction
        accumulated[i] = old_abs+np.abs(correction)
    return plastic, accumulated


def verify(document):
    c, steps, summary = (document[k] for k in ('config', 'steps', 'summary'))
    n, count = c['n'], len(steps)
    require(type(n) is int and n > 2 and count == summary['steps'] and count > 3,
            'missing increments or invalid section mesh')
    require(all(type(c[k]) in (int, float) and math.isfinite(c[k]) and c[k] > 0
                for k in ('E', 'sigma', 'length', 'width', 't', 'density', 'K', 'R', 'r'))
            and math.isfinite(c['h']) and c['h'] >= 0., 'invalid constitutive parameters')
    t = c['t']
    pitch = .5*c['length']/n
    ds = np.full(n, pitch)
    ds[0] *= .5
    EI = c['E']*c['width']*t**3/12.
    My = c['sigma']*c['width']*t*t/4.
    H = c['h']*EI
    require(min(c['r'], c['R']) > t/2., 'non-positive tool radius')

    def field(name, *dims):
        v = np.asarray([s[name] for s in steps])
        require(v.dtype.kind in 'iuf' and v.shape == (count, *dims)
                and np.isfinite(v).all(), f'invalid {name}')
        return v.astype(float, copy=False)

    phase = [s['phase'] for s in steps]
    require([k for k, group in groupby(phase)] == ['FLAT', 'BEND', 'UNLOAD'],
            'expected flat, loading and release in that order')
    first, release = phase.index('BEND'), phase.index('UNLOAD')
    require(all(s['tool'] is True for s in steps[:-1]) and steps[-1]['tool'] is False,
            'expected active tooling followed by a free state')
    roller, die = field('roller', 2), field('die_R')
    orbit = np.deg2rad(field('orbit_deg'))
    relief = field('relief_mm')
    radial = np.column_stack((np.sin(orbit), -np.cos(orbit)))
    check(roller, radial*(c['R']+c['r']+relief[:, None]), 'roller trajectory')
    require(np.min(np.diff(orbit)) >= -1.e-10 and np.ptp(orbit[first:release]) > math.pi/2.
            and np.max(np.diff(die)) <= 1.e-10 and die[-1] > t/2.
            and np.min(np.diff(relief[release:])) >= -1.e-10, 'tool chronology')
    check(die[:release], np.full(release, c['R']), 'mandrel contracted before release')
    require(release-first > 2, 'too few loading increments')
    loading = orbit[first:release]
    check(loading, np.linspace(loading[0], loading[-1], len(loading)),
          'missing or repeated loading angle')
    check(relief[first:release], np.full(len(loading), relief[first]),
          'roller relief changed during wrap')
    check(relief[:first+1], np.linspace(relief[0], relief[first], first+1),
          'missing or repeated approach increment')
    roller_clearance = 2*(roller[:, 0]-c['r'])+t
    require(roller_clearance.min() > 0., 'rollers crossed each other')

    # Reconstruct from observed centreline nodes. In this right half all
    # tangents are between 0 and pi, so z is monotone and every x except at
    # the feed clamp is positive. This excludes centreline intersections.
    xy = field('xy', n+1, 2)
    check(xy[:, 0], np.tile([0., -c['R']], (count, 1)), 'feed clamp moved')
    chord = np.diff(xy, axis=1)
    span_errors = np.linalg.norm(chord, axis=2)-pitch
    require(maxabs(span_errors) < 1.e-7, 'sheet stretching or node skip')
    angles = np.arctan2(chord[..., 1], chord[..., 0])
    check(field('theta', n), angles, 'segment angle disagrees with nodes', 1.e-9)
    check(field('turn_deg'), np.rad2deg(angles[:, -1]), 'tip angle')
    require(np.min(angles) > -1.e-8 and np.min(xy[:, 1:, 0]) > 0., 'centreline crossing')
    turn = np.diff(angles, axis=1, prepend=0.)
    curvature = turn/ds
    gap = 2*xy[:, -1, 0]
    corners = gap-t*np.abs(np.sin(angles[:, -1]))
    check(field('gap_mm'), gap, 'edge separation')
    require(corners.min() > 0. and 0. < gap[-1] < 5., 'edge overlap or open shell')
    require(maxabs(angles[0]) < 1.e-9, 'initial sheet not flat')

    plastic, accumulated = material(curvature, EI, My, H)
    check(field('plastic', n), plastic, 'plastic curvature history', 1.e-9)
    check(field('accumulated', n), accumulated, 'accumulated curvature history', 1.e-9)
    m = field('moment', n)
    constitutive_error = maxabs(m-EI*(curvature-plastic))
    require(constitutive_error < .001, 'bending constitutive relation')
    yield_excess = np.abs(m)-My-H*accumulated
    require(np.max(yield_excess) < .001, 'yield surface violated')
    yielded = 100*np.mean(accumulated > 1.e-10, axis=1)
    check(field('plastic_pct'), yielded, 'yielded sections')
    require(yielded[-1] >= 85. and maxabs(m[-1]) < .1, 'no free plastic shape')

    # A node at the feed clamp is excluded from both unilateral contacts.
    def contact(name, separation, radius):
        distance = np.linalg.norm(separation, axis=-1)
        require(distance.min() > 1.e-9, 'degenerate contact normal')
        depth = np.maximum(radius-distance, 0.)
        depth[:, 0] = 0.
        require(depth[-1].max() < 1.e-9, 'tool removed while still penetrating')
        force = field(name, n+1)
        require(force.min() >= 0., 'tensile contact force')
        check(force, c['K']*depth, name+' disagrees with contact geometry', 1.e-5)
        return force, (force/distance)[..., None]*separation

    load, roller_forces = contact('roll_n', xy-roller[:, None], c['r'])
    push, die_forces = contact('mandrel_n', xy, die[:, None])
    penetration = max(float(load.max()), float(push.max()))/c['K']
    require(penetration <= .2, 'excessive penalty penetration')
    normal_sum = load.sum(axis=1)
    check(field('load_n'), normal_sum, 'per-roller normal sum')
    require(normal_sum[first:release].max() > 0. and normal_sum[0] == 0.
            and maxabs(load[-1])+maxabs(push[-1]) == 0., 'missing forming contact or loaded free state')
    unloaded = release+int(np.flatnonzero(normal_sum[release:] == 0.)[0])
    require(unloaded < count-1 and maxabs(normal_sum[unloaded:]) == 0.,
            'no roller-clear step or re-engagement')
    require(not np.any(np.logical_and(normal_sum == 0., np.arange(count) < first)
                       & (yielded > 0.)), 'plastic deformation before loading')

    # Moment equilibrium about every independent cut of the right half.
    # Adjacent cut differences also recover the angular solver residual.
    external = cut_moments(xy, roller_forces+die_forces)
    mismatches = external - np.pad(m, ((0, 0), (0, 1)))
    residual = np.max(np.abs(np.diff(mismatches, axis=1)), axis=1)
    check(field('torque_residual'), residual, 'angular residual', 1.e-5)
    require(maxabs(residual) <= .1 and maxabs(mismatches) <= .1*n, 'section equilibrium')

    # Work for both halves. The gain of stored bending and penalty energy
    # vanishes between the flat and fully released states. Include shrinking
    # mandrel work. Trapezoidal quadrature is diagnostic, not an exact balance.
    f = roller_forces.sum(axis=1)
    wr = np.sum((f[1:]+f[:-1])*np.diff(roller, axis=0))/1000.
    fd = push.sum(axis=1)
    wm = np.sum((fd[1:]+fd[:-1])*np.diff(die))/1000.
    dissipated = 2*My*(ds@accumulated[-1])/1000.
    stored = H*(ds@np.square(accumulated[-1]))/1000.
    work_difference = (wr+wm-dissipated-stored)/(dissipated+stored)
    require(wr > 0. and dissipated > 0., 'no positive forming and plastic work')
    # Algebraic circle constrained by mirror symmetry, based on every
    # free neutral-line node. The measured mesh need not be circular.
    x, z = xy[-1].T
    r2 = x*x+z*z
    dz = z-z.mean()
    origin_z = float((dz@(r2-r2.mean()))/(2*dz@dz))
    radii = np.hypot(x, z-origin_z)
    rf = math.sqrt(float(np.mean(radii**2)))
    require(103. < 2*rf+t < 107., 'outside handoff diameter range')
    mass = c['length']*c['width']*t*c['density']/1.e9
    expected = dict(mass_kg=mass, half_nodes=n+1, steps=count,
                    loaded_gap_mm=gap[release-1], rollers_clear_gap_mm=gap[unloaded],
                    residual_gap_mm=gap[-1], residual_inner_gap_mm=corners[-1],
                    residual_outer_gap_mm=2*gap[-1]-corners[-1],
                    rms_midline_fit_mm=math.sqrt(np.mean((radii-rf)**2)),
                    geometric_center_z_mm=origin_z, fitted_od_mm=2*rf+t,
                    yielded_pct=yielded[-1], peak_per_roller_N=normal_sum.max(),
                    loaded_turn_deg=2*np.rad2deg(angles[release-1, -1]),
                    free_turn_deg=2*np.rad2deg(angles[-1, -1]),
                    effective_straight_tail_each_mm=ds[accumulated[-1] == 0.].sum(),
                    max_free_moment_Nmm=maxabs(m[-1]),
                    max_torque_residual_Nmm=residual.max(),
                    max_penetration_mm=penetration,
                    plastic_dissipation_J=dissipated, stored_hardening_J=stored,
                    min_signed_corner_gap_mm=corners.min(),
                    min_roller_clearance_mm=roller_clearance.min())
    for key, value in expected.items():
        check(summary[key], value, 'summary '+key, 1.e-5)
    return dict(verified=True, **expected,
                max_segment_length_error_mm=maxabs(span_errors),
                max_constitutive_error_Nmm=constitutive_error,
                max_cut_moment_error_Nmm=maxabs(mismatches),
                rms_cut_moment_error_Nmm=math.sqrt(np.mean(mismatches[:, :-1]**2)),
                max_radial_fit_error_mm=maxabs(radii-rf),
                signed_springback_gap_change_mm=float(gap[-1]-gap[release-1]),
                springback_turn_reduction_deg=expected['loaded_turn_deg']-expected['free_turn_deg'],
                roller_work_trapezoid_J=float(wr), mandrel_work_trapezoid_J=float(wm),
                relative_work_difference=float(work_difference),
                scope='Symmetric discrete bending model. Trapezoidal work comparison is diagnostic.')


def verify_link(bend, transfer):
    """Compare the unloaded shape with the authored PhysX fixture, before stepping."""
    c, last = bend['config'], bend['steps'][-1]
    f = transfer['fixture']
    p = np.asarray(last['xy'])
    d = np.diff(p, axis=0)
    theta = np.arctan2(d[:, 1], d[:, 0])
    tangent = (theta[:-1]+theta[1:])/2
    phi = np.r_[0., tangent, theta[-1]]
    half = c['t']/2.
    # First and last ring along y. Reflect the right half of each skin,
    # leaving the material gap open. Hash the actual float32 vertex order.
    rings = []
    for sign, end in [(1, -1), (1, 1), (-1, 1), (-1, -1)]:
        x = p[:, 0]+sign*half*np.sin(phi)
        z = p[:, 1]-sign*half*np.cos(phi)
        half_ring = np.column_stack((x, np.full(len(x), end*c['width']/2.), z))
        rings.extend([half_ring[:0:-1]*[-1., 1., 1.], half_ring])
    vertices = np.vstack(rings)*.001
    digest = hashlib.sha256(vertices.astype('<f4').tobytes()).hexdigest()
    require(digest == f['profile_sha256'] and len(vertices) == f['measured_profile_points'],
            'unloaded shell geometry differs from fixture')
    mass = c['density']*c['width']*c['t']*c['length']*1.e-9
    check(transfer['mass_kg'], mass, 'handoff mass')
    check(f['mass_kg'], mass, 'fixture mass')
    zc = (p[:-1, 1]+p[1:, 1]).mean()*.5
    check(f['com_m'], [0., 0., zc*.001], 'fixture COM', 1.e-9)
    centered = p-[0., zc]
    lo, hi = centered[:-1], centered[1:]
    second = (lo*lo+lo*hi+hi*hi)/3.
    skin = c['t']**2/12.*np.column_stack((np.sin(theta)**2, np.cos(theta)**2))
    x2, z2 = np.mean(second+skin, axis=0)
    y2 = c['width']**2/12.
    inertia = mass*1.e-6*np.array([y2+z2, x2+z2, x2+y2])
    check(f['diagonal_inertia_kgm2'], inertia, 'fixture inertia', 1.e-9)
    fork = np.asarray(transfer['feeder']['initial_fork_m'])
    support = np.max(np.abs(vertices[:, 0])-vertices[:, 2])-math.sqrt(2)*.0525
    start = fork+[0., 0., support+f['initial_clearance_m']]
    check(transfer['shell_start_m'], start, 'initial fixture registration', 1.e-8)
    return dict(profile_sha256=digest, vertices=len(vertices), mass_kg=mass,
                com_z_mm=float(zc), diagonal_inertia_kgm2=inertia.tolist(),
                registration_offset_mm=float(1000*support))


def replay(root):
    source = (Path(root)/'bend.json').read_bytes()
    document = json.loads(source)
    report = dict(verify(document), raw_sha256=hashlib.sha256(source).hexdigest())
    transfer = Path(root)/'transfer.json'
    report['fixture_link'] = (verify_link(document, json.loads(transfer.read_bytes()))
                              if transfer.is_file() else None)
    return report


if __name__ == '__main__':
    print(json.dumps(replay(sys.argv[1]), indent=2, allow_nan=False))
