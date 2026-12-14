#!/usr/bin/env python3
"""
openmc_model_run.py – EasyVVUQ wrapper for OpenMC TBM pebble-bed model.

Reads a YAML configuration file, builds and runs an OpenMC fixed-source
irradiation model of a Test Blanket Module (TBM) with Li2TiO3 ceramic pebbles,
then writes the tritium production rate to a CSV file that the EasyVVUQ
decoder can read.

Usage
-----
    python openmc_model_run.py --config config.yaml
"""

import argparse
import csv
import os
import sys

import numpy as np
import yaml

from tbm_tallies import TBM_QOIS, make_tbm_tallies, quadrature, tbm_qois_with_std
from util.mc_error import MC_STD_SUFFIX


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def load_config(config_file):
    """Load configuration from a YAML file."""
    try:
        with open(config_file, 'r') as fh:
            config = yaml.safe_load(fh)
        print(f"Configuration loaded from: {config_file}")
        return config
    except FileNotFoundError:
        print(f"Error: configuration file '{config_file}' not found.")
        return None
    except yaml.YAMLError as exc:
        print(f"Error parsing YAML file: {exc}")
        return None


# ---------------------------------------------------------------------------
# OpenMC model construction
# ---------------------------------------------------------------------------

def build_openmc_model(config):
    """
    Build an OpenMC TBM pebble-bed irradiation model from *config*.

    Geometry (from the problem statement notebook):
      * Rotating Li target wheel: layered disk (Li / Cu / H2O / Cu / vacuum /
        graphite / vacuum / Ti) inside a ZCylinder.
      * Test Blanket Module (TBM): Eurofer-97 casing filled with Li2TiO3
        ceramic – either as a solid monoblock or as randomly packed pebbles
        with air between them.
      * Room: air-filled box with vacuum boundary conditions.

    Run mode : fixed source (14.1 MeV DT-fusion neutrons in the Li target).
    QoIs     : tritium production rate (reactions per source neutron) in the
               Li2TiO3 ceramic; total neutron flux across all materials.
    """
    import openmc

    # ── Read config sections ─────────────────────────────────────────────────
    geom_cfg = config.get('geometry', {})
    mat_cfg  = config.get('materials', {})
    sim_cfg  = config.get('simulation', {})

    # ── Geometry parameters ──────────────────────────────────────────────────
    # Target layer thicknesses (cm)
    li_thickness       = float(_get_mean(geom_cfg.get('li_thickness',       0.02)))
    cu_thickness       = float(_get_mean(geom_cfg.get('cu_thickness',       0.3)))
    water_thickness    = float(_get_mean(geom_cfg.get('water_thickness',    0.6)))
    vacuum_thickness_1 = float(_get_mean(geom_cfg.get('vacuum_thickness_1', 1.5)))
    graphite_thickness = float(_get_mean(geom_cfg.get('graphite_thickness', 0.7)))
    vacuum_thickness_2 = float(_get_mean(geom_cfg.get('vacuum_thickness_2', 0.48)))
    ti_thickness       = float(_get_mean(geom_cfg.get('ti_thickness',       0.6)))
    air_gap            = float(_get_mean(geom_cfg.get('air_gap',            0.1)))
    wh_r               = float(_get_mean(geom_cfg.get('wh_r',               50.0)))

    # TBM casing dimensions (cm)
    eurofer_thickness = float(_get_mean(geom_cfg.get('eurofer_thickness', 0.5)))
    tbm_width         = float(_get_mean(geom_cfg.get('tbm_width',         7.0)))
    tbm_thickness     = float(_get_mean(geom_cfg.get('tbm_thickness',     2.0)))
    tbm_height        = float(_get_mean(geom_cfg.get('tbm_height',        3.0)))
    tbm_position_y    = float(_get_mean(geom_cfg.get('tbm_position_y',    -42.0)))

    # Pebble bed parameters (may be uncertain / UQ-varied)
    pebbles_or_monoblock = geom_cfg.get('pebbles_or_monoblock', 'pebbles')
    pebble_radius    = float(_get_mean(geom_cfg.get('pebble_radius',    0.1)))
    packing_fraction = float(_get_mean(geom_cfg.get('packing_fraction', 0.3)))

    # ── Material parameters ──────────────────────────────────────────────────
    li_ceramic_density = float(
        _get_mean(mat_cfg.get('li_ceramic', {}).get('density',        3.43)))
    li6_enrichment     = float(
        _get_mean(mat_cfg.get('li_ceramic', {}).get('li6_enrichment', 7.5)))

    # ── Simulation settings ──────────────────────────────────────────────────
    particles  = int(sim_cfg.get('particles', 10000))
    batches    = int(sim_cfg.get('batches',   100))
    seed, pebble_seed = resolve_seeds(config)
    output_dir = sim_cfg.get('output_directory', 'results/')

    os.makedirs(output_dir, exist_ok=True)

    # ── Materials ────────────────────────────────────────────────────────────
    # Li2TiO3 ceramic breeder
    li_ceramic = openmc.Material(name='Li2TiO3')
    li_ceramic.add_element('Li', 2.0, percent_type='ao',
                           enrichment=li6_enrichment,
                           enrichment_target='Li6',
                           enrichment_type='wo')
    li_ceramic.add_element('Ti', 1.0, percent_type='ao')
    li_ceramic.add_element('O',  3.0, percent_type='ao')
    li_ceramic.set_density('g/cm3', li_ceramic_density)
    li_ceramic.depletable = True

    # Eurofer-97 RAFM steel
    eurofer_97 = openmc.Material(name='Eurofer97')
    eurofer_97.add_element('C',  0.11)
    eurofer_97.add_element('Cr', 9.0)
    eurofer_97.add_element('W',  1.1)
    eurofer_97.add_element('Mn', 0.4)
    eurofer_97.add_element('Ta', 0.12)
    eurofer_97.add_nuclide('N14', 0.03)
    eurofer_97.add_element('Fe', 91.24)
    eurofer_97.set_density('g/cm3', 7.798)
    eurofer_97.depletable = False

    # Natural lithium target
    li_target = openmc.Material(name='Lithium')
    li_target.add_element('Li', 1.0)
    li_target.set_density('g/cm3', 0.534)
    li_target.depletable = False

    # Copper
    cu = openmc.Material(name='Copper')
    cu.add_element('Cu', 1.0)
    cu.set_density('g/cm3', 8.96)
    cu.depletable = False

    # Titanium
    ti_mat = openmc.Material(name='Titanium')
    ti_mat.add_element('Ti', 1.0)
    ti_mat.set_density('g/cm3', 4.506)
    ti_mat.depletable = False

    # Water coolant with thermal scattering
    h2o = openmc.Material(name='Water')
    h2o.add_nuclide('H1',  2.0)
    h2o.add_nuclide('O16', 1.0)
    h2o.add_s_alpha_beta('c_H_in_H2O')
    h2o.set_density('g/cm3', 1.0)
    h2o.depletable = False

    # Graphite shielding
    graphite = openmc.Material(name='Graphite')
    graphite.add_element('C', 1.0)
    graphite.set_density('g/cm3', 2.1)
    graphite.depletable = False

    # Air
    air = openmc.Material(name='Air')
    air.add_element('N',  0.78)
    air.add_element('O',  0.21)
    air.add_element('Ar', 0.01)
    air.set_density('g/cm3', 1.225e-3)
    air.depletable = False

    materials = openmc.Materials(
        [li_ceramic, li_target, cu, ti_mat, h2o, graphite, air, eurofer_97])

    # ── Surfaces ─────────────────────────────────────────────────────────────
    # Target wheel cylinder (z-axis)
    cylinder = openmc.ZCylinder(r=wh_r)

    # Z-planes for target layer boundaries
    z_li_lo    = -li_thickness / 2
    z_li_hi    =  li_thickness / 2
    z_cu1_hi   = z_li_hi + cu_thickness
    z_water_hi = z_cu1_hi + water_thickness
    z_cu2_hi   = z_water_hi + cu_thickness
    z_vac1_hi  = z_cu2_hi + vacuum_thickness_1
    z_graph_hi = z_vac1_hi + graphite_thickness
    z_vac2_hi  = z_graph_hi + vacuum_thickness_2
    z_ti_hi    = z_vac2_hi + ti_thickness

    li_start   = openmc.ZPlane(z0=z_li_lo)
    li_end     = openmc.ZPlane(z0=z_li_hi)
    cu_1_end   = openmc.ZPlane(z0=z_cu1_hi)
    water_end  = openmc.ZPlane(z0=z_water_hi)
    cu_2_end   = openmc.ZPlane(z0=z_cu2_hi)
    vac_1_end  = openmc.ZPlane(z0=z_vac1_hi)
    graph_end  = openmc.ZPlane(z0=z_graph_hi)
    vac_2_end  = openmc.ZPlane(z0=z_vac2_hi)
    ti_end     = openmc.ZPlane(z0=z_ti_hi)

    # TBM z-offset (starts after air gap)
    base_case = z_ti_hi + air_gap

    # TBM casing surfaces
    casing_start  = openmc.ZPlane(z0=base_case)
    casing_end    = openmc.ZPlane(z0=base_case + tbm_thickness)
    casing_left   = openmc.XPlane(x0=-(tbm_width / 2 + eurofer_thickness))
    casing_right  = openmc.XPlane(x0= (tbm_width / 2 + eurofer_thickness))
    casing_bottom = openmc.YPlane(y0=tbm_position_y - (tbm_height / 2 + eurofer_thickness))
    casing_top    = openmc.YPlane(y0=tbm_position_y + (tbm_height / 2 + eurofer_thickness))

    # TBM inner (ceramic) surfaces
    inner_start  = openmc.ZPlane(z0=base_case + eurofer_thickness)
    inner_end    = openmc.ZPlane(z0=base_case + tbm_thickness - eurofer_thickness)
    inner_left   = openmc.XPlane(x0=-tbm_width / 2)
    inner_right  = openmc.XPlane(x0= tbm_width / 2)
    inner_bottom = openmc.YPlane(y0=tbm_position_y - tbm_height / 2)
    inner_top    = openmc.YPlane(y0=tbm_position_y + tbm_height / 2)

    # Room boundary surfaces (vacuum boundary conditions)
    back_wall  = openmc.ZPlane(z0=-50.0,  boundary_type='vacuum')
    front_wall = openmc.ZPlane(z0=250.0,  boundary_type='vacuum')
    left_wall  = openmc.XPlane(x0=-150.0, boundary_type='vacuum')
    right_wall = openmc.XPlane(x0= 150.0, boundary_type='vacuum')
    floor      = openmc.YPlane(y0=-100.0, boundary_type='vacuum')
    ceiling    = openmc.YPlane(y0= 100.0, boundary_type='vacuum')

    # ── Cells ─────────────────────────────────────────────────────────────────
    # Target layer cells (inside wheel cylinder, in target z-range)
    li_target_cell  = openmc.Cell(name='Li_cell',      fill=li_target,
                                  region=-cylinder & +li_start  & -li_end)
    cu_cell_1       = openmc.Cell(name='Cu_cell_1',    fill=cu,
                                  region=-cylinder & +li_end     & -cu_1_end)
    water_cell      = openmc.Cell(name='water_cell',   fill=h2o,
                                  region=-cylinder & +cu_1_end   & -water_end)
    cu_cell_2       = openmc.Cell(name='Cu_cell_2',    fill=cu,
                                  region=-cylinder & +water_end  & -cu_2_end)
    vac_cell_1      = openmc.Cell(name='vac_cell_1',   fill=None,
                                  region=-cylinder & +cu_2_end   & -vac_1_end)
    graphite_cell   = openmc.Cell(name='graphite_cell',fill=graphite,
                                  region=-cylinder & +vac_1_end  & -graph_end)
    vac_cell_2      = openmc.Cell(name='vac_cell_2',   fill=None,
                                  region=-cylinder & +graph_end  & -vac_2_end)
    ti_cell         = openmc.Cell(name='ti_cell',      fill=ti_mat,
                                  region=-cylinder & +vac_2_end  & -ti_end)

    # TBM regions
    inner_region  = (+inner_left & -inner_right & +inner_bottom & -inner_top
                     & +inner_start & -inner_end)
    casing_region = (+casing_left & -casing_right & +casing_bottom & -casing_top
                     & +casing_start & -casing_end & ~inner_region)
    casing_cell = openmc.Cell(name='casing_cell', fill=eurofer_97,
                              region=casing_region)

    # The "wheel_region" is the target layer region inside the cylinder.
    # This is excluded from the room so that the room only fills outside the
    # cylinder target layers (and outside the TBM).
    wheel_region = -cylinder & +li_start & -ti_end

    # Room cell: air everywhere outside the wheel target layers and TBM
    room_region = (+back_wall & -front_wall & +left_wall & -right_wall
                   & +floor & -ceiling
                   & ~wheel_region & ~casing_region & ~inner_region)
    room_cell = openmc.Cell(name='room_cell', fill=air, region=room_region)

    # Base cell list (target cells, casing, room – without TBM inner filling)
    base_cells = [
        li_target_cell, cu_cell_1, water_cell, cu_cell_2,
        vac_cell_1, graphite_cell, vac_cell_2, ti_cell,
        casing_cell, room_cell,
    ]

    # ── TBM ceramic fill ──────────────────────────────────────────────────────
    if pebbles_or_monoblock == 'monoblock':
        inner_cell = openmc.Cell(name='inner_cell', fill=li_ceramic,
                                 region=inner_region)
        all_cells = base_cells + [inner_cell]

    else:  # pebble bed
        sphere_locations = _pack_spheres_seeded(
            openmc, inner_region, pebble_radius, packing_fraction, pebble_seed)
        print(f"Packed {len(sphere_locations)} pebbles "
              f"(r={pebble_radius} cm, pf={packing_fraction}, seed={pebble_seed})")

        # One Li2TiO3 cell per pebble (inside sphere)
        pebble_surfaces = []
        pebble_cells = []
        for loc in sphere_locations:
            sph = openmc.Sphere(x0=float(loc[0]), y0=float(loc[1]),
                                z0=float(loc[2]), r=pebble_radius)
            pebble_surfaces.append(sph)
            pebble_cells.append(openmc.Cell(fill=li_ceramic, region=-sph))

        # Air fills the space between pebbles inside the TBM
        air_between = inner_region
        for sph in pebble_surfaces:
            air_between = air_between & (+sph)
        inner_cell = openmc.Cell(name='inner_cell', fill=air, region=air_between)

        all_cells = base_cells + pebble_cells + [inner_cell]

    geometry = openmc.Geometry(all_cells)

    # ── Settings ─────────────────────────────────────────────────────────────
    settings = openmc.Settings()
    settings.batches   = batches
    settings.particles = particles
    settings.seed      = seed
    settings.run_mode  = 'fixed source'

    # 14.1 MeV isotropic neutron source in the Li target layer (unbiased).
    # With simulation.source_strata.enabled, main() replaces it per stratum.
    settings.source = make_unstratified_source(config)

    # ── Tallies ───────────────────────────────────────────────────────────────
    # TBR: all tritium-producing reactions in the Li2TiO3 ceramic per source
    # neutron.  'H3-production' includes Li-7(n,n't)a (MT 33), which matters
    # for 14 MeV neutrons in 92.5 % Li-7; '(n,t)' (MT 105, mainly Li-6(n,t)a)
    # alone misses it.  The (n,t)-only value is kept as a separate QoI for
    # comparison with earlier campaigns.
    tally = openmc.Tally(name='tritium_production')
    tally.filters = [openmc.MaterialFilter([li_ceramic])]
    tally.scores  = ['H3-production']

    tally_nt = openmc.Tally(name='tritium_production_nt')
    tally_nt.filters = [openmc.MaterialFilter([li_ceramic])]
    tally_nt.scores  = ['(n,t)']

    # Score total neutron flux across all materials
    flux_tally = openmc.Tally(name='total_neutron_flux')
    flux_tally.scores = ['flux']

    # Neutron flux inside the TBM (ceramic material)
    tbm_inner_flux_tally = openmc.Tally(name='tbm_inner_flux')
    tbm_inner_flux_tally.filters = [openmc.MaterialFilter([li_ceramic])]
    tbm_inner_flux_tally.scores = ['flux']

    # Heating in the TBM (energy deposition in ceramic)
    tbm_heating_tally = openmc.Tally(name='tbm_heating')
    tbm_heating_tally.filters = [openmc.MaterialFilter([li_ceramic])]
    tbm_heating_tally.scores = ['heating']

    # TBM neutron balance: incident / leakage partial currents through the
    # outer casing box, reactions and residence time (see tbm_tallies.py)
    tbm_casing_surfaces = [casing_start, casing_end, casing_left,
                           casing_right, casing_bottom, casing_top]
    target_cells = [li_target_cell, cu_cell_1, water_cell, cu_cell_2,
                    vac_cell_1, graphite_cell, vac_cell_2, ti_cell]
    tbm_cells = [c for c in all_cells
                 if c not in target_cells and c is not room_cell]
    tbm_balance_tallies = make_tbm_tallies(
        room_cell, casing_cell, tbm_cells, tbm_casing_surfaces)

    tallies = openmc.Tallies([
        tally, tally_nt, flux_tally,
        tbm_inner_flux_tally, tbm_heating_tally,
        *tbm_balance_tallies,
    ])

    # ── Assemble model ────────────────────────────────────────────────────────
    model = openmc.Model(
        geometry=geometry,
        materials=materials,
        settings=settings,
        tallies=tallies,
    )

    return model, output_dir


# ---------------------------------------------------------------------------
# Source and stratified source sampling
# ---------------------------------------------------------------------------

def source_box(config):
    """
    ``(lo, hi)`` corners of the source box: the Li layer, x and y within
    +-(wh_r - 1) cm (a square; its corners lie outside the wheel cylinder).
    """
    geom_cfg = config.get('geometry', {})
    wh_r = float(_get_mean(geom_cfg.get('wh_r', 50.0)))
    li_thickness = float(_get_mean(geom_cfg.get('li_thickness', 0.02)))
    half = wh_r - 1.0
    return ((-half, -half, -li_thickness / 2), (half, half, li_thickness / 2))


def source_strengths(boxes):
    """
    Source strengths for disjoint *boxes*: their x-y areas normalised to sum 1.

    OpenMC samples the sources in proportion to their strengths AND scales
    every tally by the total strength, so the strengths must sum to 1 for
    results per source neutron.
    """
    areas = [(hi[0] - lo[0]) * (hi[1] - lo[1]) for lo, hi in boxes]
    total = sum(areas)
    return [a / total for a in areas]


def make_source(boxes):
    """14.1 MeV isotropic source, uniform over the union of disjoint *boxes*."""
    import openmc
    energy = openmc.stats.Discrete([14.1e6], [1.0])
    sources = [openmc.IndependentSource(space=openmc.stats.Box(list(lo), list(hi)),
                                        energy=energy, strength=w)
               for (lo, hi), w in zip(boxes, source_strengths(boxes))]
    return sources[0] if len(sources) == 1 else sources


def source_shape(config):
    """
    ``simulation.source_shape``: ``'disk'`` = uniform over the Li layer of
    the target wheel within ``source_radius`` (default wh_r - 1 cm; the
    physical wheel source), ``'square'`` = the original box of side
    2 (wh_r - 1) cm, whose corners lie outside the wheel (default when the key
    is absent, so configs of earlier campaigns reproduce).
    """
    shape = config.get('simulation', {}).get('source_shape', 'square')
    if shape not in ('disk', 'square'):
        raise ValueError(f"simulation.source_shape must be 'disk' or 'square', got {shape!r}")
    return shape


def source_disk(config):
    """``(radius, z_lo, z_hi)`` of the disk source in the Li layer."""
    geom_cfg = config.get('geometry', {})
    wh_r = float(_get_mean(geom_cfg.get('wh_r', 50.0)))
    li_thickness = float(_get_mean(geom_cfg.get('li_thickness', 0.02)))
    radius = config.get('simulation', {}).get('source_radius')
    radius = wh_r - 1.0 if radius is None else float(radius)
    if not 0.0 < radius <= wh_r:
        raise ValueError(f"source_radius must be in (0, wh_r={wh_r}], got {radius}")
    return radius, -li_thickness / 2, li_thickness / 2


def make_disk_source(radius, z_lo, z_hi):
    """14.1 MeV isotropic source, uniform over a disk (pdf of r proportional to r)."""
    import openmc
    space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.PowerLaw(0.0, radius, 1.0),
        phi=openmc.stats.Uniform(0.0, 2.0 * np.pi),
        z=openmc.stats.Uniform(z_lo, z_hi))
    return openmc.IndependentSource(space=space,
                                    energy=openmc.stats.Discrete([14.1e6], [1.0]),
                                    strength=1.0)


def make_unstratified_source(config):
    """The physical (unbiased) source selected by ``simulation.source_shape``."""
    if source_shape(config) == 'disk':
        return make_disk_source(*source_disk(config))
    return make_source([source_box(config)])


def source_strata(config):
    """
    Split the source box into a NEAR stratum (square of half-width
    ``source_strata.half_width`` around the TBM footprint, clipped to the box)
    and a FAR stratum (the rest, as up to 4 boxes).

    Returns a list of dicts ``{name, probability, fraction, boxes}``:
    ``probability`` = share of the true (uniform) source, ``fraction`` =
    share of the histories spent on the stratum.  Combining the strata with
    ``combine_strata`` gives an unbiased estimate for any fraction.
    """
    if source_shape(config) == 'disk':
        return disk_source_strata(config)
    sc = config.get('simulation', {}).get('source_strata', {}) or {}
    geom_cfg = config.get('geometry', {})
    hw = float(sc.get('half_width', 15.0))
    f_near = float(sc.get('near_fraction', 0.5))
    if not 0.0 < f_near < 1.0:
        raise ValueError(f"source_strata.near_fraction must be in (0, 1), got {f_near}")
    cx = 0.0
    cy = float(_get_mean(geom_cfg.get('tbm_position_y', -42.0)))
    (x0, y0, z0), (x1, y1, z1) = source_box(config)
    nx0, nx1 = max(x0, cx - hw), min(x1, cx + hw)
    ny0, ny1 = max(y0, cy - hw), min(y1, cy + hw)
    if nx0 >= nx1 or ny0 >= ny1:
        raise ValueError("source_strata near square does not overlap the source box")
    near = [((nx0, ny0, z0), (nx1, ny1, z1))]
    far = [b for b in (
        ((x0, y0, z0), (x1, ny0, z1)),      # below the near square (full width)
        ((x0, ny1, z0), (x1, y1, z1)),      # above (full width)
        ((x0, ny0, z0), (nx0, ny1, z1)),    # left
        ((nx1, ny0, z0), (x1, ny1, z1)),    # right
    ) if b[1][0] > b[0][0] and b[1][1] > b[0][1]]

    def area(boxes):
        return sum((hi[0] - lo[0]) * (hi[1] - lo[1]) for lo, hi in boxes)

    total = (x1 - x0) * (y1 - y0)
    return [
        {'name': 'near', 'probability': area(near) / total, 'fraction': f_near, 'boxes': near},
        {'name': 'far', 'probability': area(far) / total, 'fraction': 1.0 - f_near, 'boxes': far},
    ]


def sector_area(r0, r1, phi0, phi1):
    """Area of the annular sector r0 <= r <= r1, phi0 <= phi <= phi1."""
    return 0.5 * (phi1 - phi0) * (r1 ** 2 - r0 ** 2)


def disk_source_strata(config):
    """
    Polar strata of the disk source (``source_shape: disk``).

    NEAR = annular sector around the TBM footprint centre (r_c = |tbm_position_y|,
    phi_c = direction of the TBM): r in [r_c - h, min(r_c + h, R)],
    phi in phi_c +- h / r_c, with h = ``source_strata.half_width``.
    FAR = the rest of the disk: inner disk r < r_c - h, the rest of the
    annulus, and the outer ring r > r_c + h if inside the disk.  Each piece is
    sampled uniformly in area (r ~ PowerLaw n=1, phi uniform), so the
    strata are exact.  Same return format as ``source_strata`` with
    ``sectors`` = list of (r0, r1, phi0, phi1, z0, z1) instead of ``boxes``.
    """
    sc = config.get('simulation', {}).get('source_strata', {}) or {}
    geom_cfg = config.get('geometry', {})
    h = float(sc.get('half_width', 15.0))
    f_near = float(sc.get('near_fraction', 0.5))
    if not 0.0 < f_near < 1.0:
        raise ValueError(f"source_strata.near_fraction must be in (0, 1), got {f_near}")
    R, z0, z1 = source_disk(config)
    y_tbm = float(_get_mean(geom_cfg.get('tbm_position_y', -42.0)))
    r_c = abs(y_tbm)
    phi_c = float(np.arctan2(y_tbm, 0.0))
    r0, r1 = max(0.0, r_c - h), min(R, r_c + h)
    if r_c <= 0.0 or r0 >= r1:
        raise ValueError("source_strata near sector does not fit in the source disk")
    dphi = min(h / r_c, np.pi)
    near = [(r0, r1, phi_c - dphi, phi_c + dphi, z0, z1)]
    far = []
    if r0 > 0.0:
        far.append((0.0, r0, 0.0, 2.0 * np.pi, z0, z1))
    if dphi < np.pi:
        far.append((r0, r1, phi_c + dphi, phi_c + 2.0 * np.pi - dphi, z0, z1))
    if r1 < R:
        far.append((r1, R, 0.0, 2.0 * np.pi, z0, z1))

    def area(secs):
        return sum(sector_area(a, b, p, q) for a, b, p, q, _, _ in secs)

    total = np.pi * R ** 2
    return [
        {'name': 'near', 'probability': area(near) / total, 'fraction': f_near, 'sectors': near},
        {'name': 'far', 'probability': area(far) / total, 'fraction': 1.0 - f_near, 'sectors': far},
    ]


def make_sector_source(sectors):
    """14.1 MeV isotropic source, uniform in area over disjoint annular *sectors*."""
    import openmc
    areas = [sector_area(a, b, p, q) for a, b, p, q, _, _ in sectors]
    total = sum(areas)
    energy = openmc.stats.Discrete([14.1e6], [1.0])
    sources = []
    for (r0, r1, p0, p1, z0, z1), a in zip(sectors, areas):
        space = openmc.stats.CylindricalIndependent(
            r=openmc.stats.PowerLaw(r0, r1, 1.0),
            phi=openmc.stats.Uniform(p0, p1),
            z=openmc.stats.Uniform(z0, z1))
        sources.append(openmc.IndependentSource(space=space, energy=energy,
                                                strength=a / total))
    return sources[0] if len(sources) == 1 else sources


def make_stratum_source(stratum):
    """Source of one stratum (box pieces for the square, sectors for the disk)."""
    if 'sectors' in stratum:
        return make_sector_source(stratum['sectors'])
    return make_source(stratum['boxes'])


def stratum_seed(seed, index):
    """Independent OpenMC seed for stratum *index* of a run with seed *seed*."""
    ss = np.random.SeedSequence([int(seed), int(index)])
    return int(ss.generate_state(1, dtype=np.uint32)[0]) + 1


def combine_strata(strata_results, qoi_names):
    """
    Stratified estimate: Q = sum_k p_k Q_k, std = sqrt(sum_k p_k^2 std_k^2).

    *strata_results*: list of ``(probability, results_dict)``, each results
    dict holding ``q`` and ``q_mc_std`` per QoI (as from ``extract_qois``).
    """
    combined = {}
    for q in qoi_names:
        if q in NONLINEAR_QOIS:
            continue
        vals = [(p, r.get(q, float('nan')), r.get(q + MC_STD_SUFFIX, float('nan')))
                for p, r in strata_results]
        combined[q] = float(sum(p * v for p, v, _ in vals))
        combined[q + MC_STD_SUFFIX] = float(np.sqrt(sum((p * e) ** 2 for p, _, e in vals)))
    if 'tbr_local' in qoi_names:
        combined.update(ratio_qoi(combined, 'tritium_production_rate', 'tbm_incident_flux',
                                  'tbr_local'))
    return combined


# QoIs that are not linear in the source (ratios): recomputed from the
# combined numerator and denominator, never summed over strata.
NONLINEAR_QOIS = ('tbr_local',)


def ratio_qoi(results, num, den, name):
    """``name = num / den`` from *results*, MC std by the ratio rule (independent)."""
    try:
        a, ea = results[num], results[num + MC_STD_SUFFIX]
        b, eb = results[den], results[den + MC_STD_SUFFIX]
        value = a / b
        std = abs(value) * float(np.hypot(ea / a, eb / b))
    except (KeyError, ZeroDivisionError):
        print(f"  ERROR: {name} needs {num} and {den} in output.qoi")
        value = std = float('nan')
    return {name: value, name + MC_STD_SUFFIX: std}


def strata_diagnostics(strata, strata_results, histories, qoi_names):
    """
    Per QoI: per-history variance v_k = std_k^2 * N_k of each stratum, the
    optimal near fraction (N_k proportional to p_k sqrt(v_k)) and the variance
    gain of the used and of the optimal split over unbiased sampling with the
    same total histories.  Returns a list of row dicts.
    """
    rows = []
    for q in qoi_names:
        if q in NONLINEAR_QOIS:
            continue
        p = np.array([s['probability'] for s in strata])
        f = np.array([s['fraction'] for s in strata])
        n = f * histories
        Q = np.array([r.get(q, np.nan) for r in strata_results])
        e = np.array([r.get(q + MC_STD_SUFFIX, np.nan) for r in strata_results])
        v = e ** 2 * n
        mean = float(np.sum(p * Q))
        v_unbiased = float(np.sum(p * v) + np.sum(p * (Q - mean) ** 2))
        v_used = float(np.sum(p ** 2 * v / f))
        s = p * np.sqrt(v)
        v_opt = float(np.sum(s) ** 2)
        row = {'qoi': q, 'value': mean}
        for k, st in enumerate(strata):
            row[f"{st['name']}_value"] = float(Q[k])
            row[f"{st['name']}_rel_err"] = float(e[k] / abs(Q[k])) if Q[k] else float('nan')
            row[f"{st['name']}_share_of_value"] = float(p[k] * Q[k] / mean) if mean else float('nan')
        row['optimal_near_fraction'] = float(s[0] / np.sum(s)) if np.sum(s) > 0 else float('nan')
        row['gain_used_split'] = v_unbiased / v_used if v_used > 0 else float('nan')
        row['gain_optimal_split'] = v_unbiased / v_opt if v_opt > 0 else float('nan')
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Results extraction
# ---------------------------------------------------------------------------

def extract_qois(statepoint_file, qoi_names):
    """
    Extract quantities of interest from an OpenMC statepoint file.

    Parameters
    ----------
    statepoint_file : str
        Path to the statepoint HDF5 file written by OpenMC.
    qoi_names : list[str]
        Names of QoIs requested in the config.
        Supported: ``'tritium_production_rate'`` (H3-production),
        ``'tritium_production_nt'`` ((n,t) only), ``'total_neutron_flux'``,
        ``'tbm_incident_flux'``, ``'tbm_inner_flux'``, ``'tbm_heating'``,
        ``'tbm_neutron_leakage'``, ``'k_eff'``.

    Returns
    -------
    dict
        Mapping from QoI name to value, plus ``<qoi>_mc_std``: the run's
        1-sigma Monte Carlo uncertainty of that QoI (see util/mc_error.py).
    """
    import openmc

    # Map QoI config names to their OpenMC tally names
    _tally_map = {
        'tritium_production_rate': 'tritium_production',
        'tritium_production_nt':   'tritium_production_nt',
        'total_neutron_flux':      'total_neutron_flux',
        'tbm_inner_flux':          'tbm_inner_flux',
        'tbm_heating':             'tbm_heating',
    }

    results = {}
    with openmc.StatePoint(statepoint_file) as sp:
        if 'k_eff' in qoi_names:
            k_combined = sp.keff
            results['k_eff'] = float(k_combined.n)
            print(f"  k_eff = {k_combined}")

        tbm_values, tbm_stds = {}, {}
        if any(q in TBM_QOIS for q in qoi_names) or 'tbr_local' in qoi_names:
            try:
                tbm_values, tbm_stds = tbm_qois_with_std(sp)
            except Exception as exc:
                print(f"  ERROR: could not extract TBM balance QoIs: {exc}")

        for qoi in qoi_names:
            if qoi in ('k_eff', 'tbr_local'):
                continue
            if qoi in TBM_QOIS:
                results[qoi] = tbm_values.get(qoi, float('nan'))
                results[qoi + MC_STD_SUFFIX] = tbm_stds.get(qoi, float('nan'))
                _print_qoi(qoi, results)
                continue
            tally_name = _tally_map.get(qoi)
            if tally_name is None:
                print(f"  Warning: unknown QoI '{qoi}' – skipping.")
                continue
            try:
                # Sum of the tally means over all filter bins.  Read the
                # array directly: get_pandas_dataframe() fails with pandas 3.
                tally = sp.get_tally(name=tally_name)
                results[qoi] = float(tally.mean.sum())
                # exact for single-bin tallies (all current ones)
                results[qoi + MC_STD_SUFFIX] = quadrature(tally.std_dev)
                _print_qoi(qoi, results)
            except Exception as exc:
                # NaN, not 0.0: a failed extraction must not look like a result
                print(f"  ERROR: could not extract {qoi}: {exc}")
                results[qoi] = float('nan')
                results[qoi + MC_STD_SUFFIX] = float('nan')

        if 'tbr_local' in qoi_names:
            results.update(local_tbr(sp, tbm_values, tbm_stds))
            _print_qoi('tbr_local', results)

    return results


def local_tbr(sp, tbm_values=None, tbm_stds=None):
    """
    Local TBR: tritons produced in the ceramic (H3-production) per neutron
    entering the TBM box (``tbm_incident_flux`` crossings).  A full blanket
    has TBR = 1 when it produces one triton per source neutron; for this
    small module the per-source value is ~1e-6 because it intercepts only
    ~0.2 % of the source, so the per-incident-neutron value is the one to
    compare with blanket designs.  MC std: ratio rule with the two errors
    treated as independent.
    """
    if not tbm_values:
        tbm_values, tbm_stds = tbm_qois_with_std(sp)
    try:
        t = sp.get_tally(name='tritium_production')
        tbr, tbr_std = float(t.mean.sum()), quadrature(t.std_dev)
        inc, inc_std = tbm_values['tbm_incident_flux'], tbm_stds['tbm_incident_flux']
        value = tbr / inc
        std = abs(value) * float(np.hypot(tbr_std / tbr, inc_std / inc))
    except Exception as exc:  # noqa: BLE001 – NaN, never a fake number
        print(f"  ERROR: could not compute tbr_local: {exc}")
        value = std = float('nan')
    return {'tbr_local': value, 'tbr_local' + MC_STD_SUFFIX: std}


def _print_qoi(qoi, results):
    value, std = results[qoi], results.get(qoi + MC_STD_SUFFIX, float('nan'))
    rel = abs(std / value) * 100 if value else float('nan')
    print(f"  {qoi} = {value:.4e} ± {std:.2e} (MC, {rel:.1f}%)")


def save_results_csv(results, output_file):
    """Write QoI results to a CSV file for EasyVVUQ's SimpleCSV decoder."""
    fieldnames = list(results.keys())
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(results)
    print(f"Results saved to {output_file}")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def resolve_seeds(config):
    """
    Return ``(openmc_seed, pebble_seed)`` for this run.

    ``simulation.seed`` (default 1) seeds OpenMC transport;
    ``geometry.pebble_seed`` seeds pebble packing and defaults to the OpenMC
    seed.  In a UQ campaign the encoder writes both per run.
    """
    seed = int(config.get('simulation', {}).get('seed', 1))
    pebble_seed = config.get('geometry', {}).get('pebble_seed')
    pebble_seed = seed if pebble_seed is None else int(pebble_seed)
    return seed, pebble_seed


def _pack_spheres_seeded(openmc, region, radius, pf, seed):
    """
    Call ``openmc.model.pack_spheres`` reproducibly.

    Newer OpenMC accepts ``seed=`` (passed to Python's ``random``); older
    versions do not, so the global ``random`` and ``numpy.random`` states are
    seeded as well.
    """
    import inspect
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed % 2**32)
    kwargs = dict(region=region, radius=radius, pf=pf)
    if 'seed' in inspect.signature(openmc.model.pack_spheres).parameters:
        kwargs['seed'] = seed
    return openmc.model.pack_spheres(**kwargs)



def run_stratified(model, config, qoi_names, statepoint_file):
    """
    Run each source stratum in ``stratum_<name>/`` with its share of the
    histories and an independent seed; return the combined QoIs.  Writes
    ``strata_results.csv`` (per-stratum values) and
    ``strata_diagnostics.csv`` (optimal split, variance gains).
    """
    import pandas as pd
    strata = source_strata(config)
    particles = int(model.settings.particles)
    batches = int(model.settings.batches)
    seed = int(model.settings.seed)
    per_stratum, rows = [], []
    for k, st in enumerate(strata):
        cwd = f"stratum_{st['name']}"
        model.settings.source = make_stratum_source(st)
        model.settings.particles = max(1, int(round(particles * st['fraction'])))
        model.settings.seed = stratum_seed(seed, k)
        print(f"  Stratum {st['name']}: p = {st['probability']:.4f}, "
              f"{model.settings.particles} particles/batch, seed {model.settings.seed}")
        model.run(cwd=cwd)
        res = extract_qois(os.path.join(cwd, statepoint_file), qoi_names)
        per_stratum.append(res)
        rows.append({'stratum': st['name'], 'probability': st['probability'],
                     'fraction': st['fraction'], 'particles': model.settings.particles,
                     'batches': batches, 'seed': model.settings.seed, **res})
    model.settings.particles, model.settings.seed = particles, seed
    pd.DataFrame(rows).to_csv('strata_results.csv', index=False)
    pd.DataFrame(strata_diagnostics(strata, per_stratum, particles * batches,
                                    qoi_names)).to_csv('strata_diagnostics.csv', index=False)
    results = combine_strata([(st['probability'], r) for st, r in zip(strata, per_stratum)],
                             qoi_names)
    print("  Stratified (combined) QoIs:")
    for q in qoi_names:
        _print_qoi(q, results)
    return results


def _get_mean(value):
    """
    Return the mean/nominal value regardless of whether *value* is a plain
    scalar or a mapping that contains a 'mean' key (UQ-spec format).

    This function is the single gateway for reading any parameter from the
    YAML config.  When adding a **new** uncertain parameter you only need to:

    1. Add it to ``model_config.yaml`` with ``mean`` / ``relative_stdev`` /
       ``pdf`` keys (or as a plain scalar for a fixed parameter).
    2. Read it in ``build_openmc_model()`` through ``_get_mean()``.

    The UQ layer (``easyvvuq_openmc.py``) will auto-discover the parameter
    from the config structure – no further code changes are required there.
    """
    if isinstance(value, dict):
        return value.get('mean', 0.0)
    return value


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n ! Entering OpenMC EasyVVUQ model wrapper (TBM pebble-bed) !\n")

    parser = argparse.ArgumentParser(
        description='Run OpenMC TBM pebble-bed model with YAML configuration'
    )
    parser.add_argument(
        '--config', '-c',
        default='config.yaml',
        help='Path to YAML configuration file (default: config.yaml)',
    )
    args = parser.parse_args()

    print(f"Python executable : {sys.executable}")
    print(f"Configuration file: {args.config}")
    print(f"Working directory : {os.getcwd()}")

    config = load_config(args.config)
    if config is None:
        print("Failed to load configuration – aborting.")
        sys.exit(1)

    # Build model
    model, output_dir = build_openmc_model(config)

    # Run OpenMC (writes statepoint.*.h5 to the working directory)
    last_batch = config.get('simulation', {}).get('batches', 150)
    statepoint_file = f"statepoint.{last_batch:d}.h5"

    qoi_names = config.get('output', {}).get('qoi', ['k_eff'])
    strata_cfg = config.get('simulation', {}).get('source_strata', {}) or {}
    if strata_cfg.get('enabled'):
        results = run_stratified(model, config, qoi_names, statepoint_file)
    else:
        model.run()
        results = extract_qois(statepoint_file, qoi_names)

    # Record the seeds actually used (decoded and stored by EasyVVUQ)
    results['openmc_seed'], results['pebble_seed'] = resolve_seeds(config)

    # Write CSV for EasyVVUQ decoder
    results_file = config.get('output', {}).get('results_file', 'results.csv')
    save_results_csv(results, results_file)

    print("OpenMC simulation completed successfully!")
    return results


if __name__ == "__main__":
    main()
