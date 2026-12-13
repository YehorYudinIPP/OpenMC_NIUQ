#!/usr/bin/env python3
"""
diagnose_tbm_currents.py - check what the TBM surface-current QoIs measure.

Builds the model exactly as ``openmc_model_run.build_openmc_model`` does, then
adds diagnostic tallies next to the production ones:

  A. ``tbm_incident_flux`` / ``tbm_neutron_leakage`` as currently defined
     (SurfaceFilter on the 6 casing planes, score 'current'), per face.
     OpenMC scores a signed net current (+ along the plane normal) for every
     crossing of the *infinite* plane, also outside the TBM.
  B. True partial currents through the TBM outer faces:
       incident = room_cell -> casing_cell   (CellFromFilter + CellFilter)
       leakage  = casing_cell -> room_cell
     with a per-face SurfaceFilter bin; abs() per bin is the partial current.
  C. Whole-domain balance: net current through the 6 vacuum walls (all
     outward, so = escape probability) and total absorption.
     escape + absorption should be ~1 per source neutron.

Usage (from uq/, in an env with OpenMC + nuclear data):
    python diagnose_tbm_currents.py --config config/model_config.yaml \
        --particles 20000 --batches 20 --workdir diag_run
"""

import argparse
import os

import numpy as np
import yaml

from openmc_model_run import build_openmc_model
from tbm_tallies import tbm_qois_from_statepoint


def _outer_casing_surfaces(casing_cell, inner_cell):
    """Return the 6 outer casing planes (casing surfaces not bounding the inner region)."""
    casing = casing_cell.region.get_surfaces()
    inner = inner_cell.region.get_surfaces()
    return [s for sid, s in casing.items() if sid not in inner]


def add_diagnostic_tallies(model):
    import openmc

    cells = {c.name: c for c in model.geometry.get_all_cells().values()}
    room, casing, inner = cells['room_cell'], cells['casing_cell'], cells['inner_cell']
    faces = _outer_casing_surfaces(casing, inner)
    walls = [s for s in model.geometry.get_all_surfaces().values()
             if s.boundary_type == 'vacuum']
    assert len(faces) == 6, f"expected 6 casing faces, got {len(faces)}"
    assert len(walls) == 6, f"expected 6 vacuum walls, got {len(walls)}"

    face_f = openmc.SurfaceFilter(faces)
    new = []

    t = openmc.Tally(name='diag_A_net_current_infinite_planes')
    t.filters = [face_f]
    t.scores = ['current']
    new.append(t)

    t = openmc.Tally(name='diag_B_incident_room_to_casing')
    t.filters = [openmc.CellFromFilter([room]), openmc.CellFilter([casing]), face_f]
    t.scores = ['current']
    new.append(t)

    t = openmc.Tally(name='diag_B_leakage_casing_to_room')
    t.filters = [openmc.CellFromFilter([casing]), openmc.CellFilter([room]), face_f]
    t.scores = ['current']
    new.append(t)

    t = openmc.Tally(name='diag_C_escape_vacuum_walls')
    t.filters = [openmc.SurfaceFilter(walls)]
    t.scores = ['current']
    new.append(t)

    t = openmc.Tally(name='diag_C_total_absorption')
    t.scores = ['absorption']
    new.append(t)

    model.tallies.extend(new)
    return faces, walls


def _face_label(s):
    kind = type(s).__name__
    coeff = {'XPlane': 'x0', 'YPlane': 'y0', 'ZPlane': 'z0'}.get(kind)
    return f"{kind}({coeff}={getattr(s, coeff):+.3f}) id={s.id}" if coeff else f"{kind} id={s.id}"


def report(sp_path, faces):
    import openmc

    with openmc.StatePoint(sp_path) as sp:
        def vals(name):
            t = sp.get_tally(name=name)
            return t.mean.ravel(), t.std_dev.ravel()

        print("\n=== Production TBM QoIs (as written to results.csv) ===")
        for name, value in tbm_qois_from_statepoint(sp).items():
            print(f"  {name:28s} {value:+.5e}")

        print("\n=== A: net current per infinite casing plane (sign = along +normal) ===")
        mA, sA = vals('diag_A_net_current_infinite_planes')
        for f, m, s in zip(faces, mA, sA):
            print(f"  {_face_label(f):34s} {m:+.5e} ± {s:.1e}")
        print(f"  {'sum':34s} {mA.sum():+.5e}")

        print("\n=== B: true TBM partial currents (abs per face) ===")
        mI, sI = vals('diag_B_incident_room_to_casing')
        mL, sL = vals('diag_B_leakage_casing_to_room')
        for f, i, l in zip(faces, mI, mL):
            print(f"  {_face_label(f):34s} in {abs(i):.5e}   out {abs(l):.5e}")
        J_in, J_out = np.abs(mI).sum(), np.abs(mL).sum()
        print(f"  {'total':34s} in {J_in:.5e}   out {J_out:.5e}   "
              f"net absorbed/removed in TBM = {J_in - J_out:.5e}")

        print("\n=== C: whole-domain neutron balance (per source neutron) ===")
        # Vacuum walls are only crossed outwards: one sign per wall bin.
        mE, _ = vals('diag_C_escape_vacuum_walls')
        mAbs, _ = vals('diag_C_total_absorption')
        escape = np.abs(mE).sum()
        print(f"  escape through vacuum walls : {escape:.5f}  "
              f"(OpenMC leakage fraction: {float(sp.global_tallies['mean'][-1]):.5f})")
        print(f"  total absorption            : {mAbs.sum():.5f}")
        print(f"  escape + absorption         : {escape + mAbs.sum():.5f}  "
              "(= 1 + net (n,xn) multiplication in the whole domain)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', '-c', default='config/model_config.yaml')
    ap.add_argument('--particles', type=int, default=None, help='override simulation.particles')
    ap.add_argument('--batches', type=int, default=None, help='override simulation.batches')
    ap.add_argument('--workdir', default='diag_run', help='directory for OpenMC files')
    args = ap.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)
    sim = config.setdefault('simulation', {})
    if args.particles:
        sim['particles'] = args.particles
    if args.batches:
        sim['batches'] = args.batches

    model, _ = build_openmc_model(config)
    faces, _ = add_diagnostic_tallies(model)

    os.makedirs(args.workdir, exist_ok=True)
    sp_path = model.run(cwd=args.workdir)
    report(sp_path, faces)


if __name__ == '__main__':
    main()
