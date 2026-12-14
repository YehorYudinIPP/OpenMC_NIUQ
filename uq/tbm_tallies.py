"""
tbm_tallies.py - TBM neutron balance tallies shared by all OpenMC model scripts.

The TBM "box" is the outer Eurofer casing cuboid and everything inside it
(casing, optional graphite liner, ceramic / pebbles, inter-pebble air).
All quantities are per source neutron.

Definitions
-----------
tbm_incident_flux
    Neutron crossings from the room into the TBM box, summed over its 6 outer
    faces: OpenMC ``current`` score with CellFromFilter(room) + CellFilter(casing)
    + SurfaceFilter(face).  The direction is fixed by the cell transition, not by
    the plane normal.  OpenMC signs each crossing by the plane normal
    (+x/+y/+z), so all crossings in one (face, direction) bin share one sign;
    the QoI is the sum of |bin| over the faces.
tbm_neutron_leakage
    The same, for crossings casing -> room.
tbm_absorption
    Absorption (neutron-disappearance) reactions in all TBM cells.
tbm_neutron_multiplication
    Extra neutrons created in the TBM: (n,2n) + 2 (n,3n) + 3 (n,4n).
tbm_net_inflow
    incident - leakage.
tbm_balance_residual
    (incident - leakage) - (absorption - multiplication).  Particle conservation
    in a fixed-source run makes this zero up to statistical noise and the minor
    multiplying channels that are not tallied (e.g. (n,2np), (n,2na)).
tbm_neutron_residence_time
    Integral of flux / v over the TBM = mean time [s] a source neutron spends in
    the TBM.  For a steady source of S n/s, the neutron inventory present in the
    TBM at any instant is S * tbm_neutron_residence_time.

Notes
-----
Counts are surface *crossings*: a neutron that enters, leaves and re-enters
counts twice as incident and twice as leakage.  The balance holds either way.
OpenMC fixed-source histories run to completion (no time cutoff), so no
neutrons remain "in flight" at the end of a run; the inventory above is the
steady-state interpretation.
"""

TBM_QOIS = (
    'tbm_incident_flux',
    'tbm_neutron_leakage',
    'tbm_absorption',
    'tbm_neutron_multiplication',
    'tbm_net_inflow',
    'tbm_balance_residual',
    'tbm_neutron_residence_time',
)

# Neutron multiplication reactions -> number of *extra* neutrons per reaction
_NXN_EXTRA = {'(n,2n)': 1, '(n,3n)': 2, '(n,4n)': 3}


def make_tbm_tallies(room_cell, casing_cell, tbm_cells, casing_faces):
    """
    Build the TBM balance tallies.

    Parameters
    ----------
    room_cell : openmc.Cell
        Cell surrounding the TBM box.
    casing_cell : openmc.Cell
        Outer TBM shell; the only TBM cell touching ``room_cell``.
    tbm_cells : list[openmc.Cell]
        Every cell inside the TBM box (casing included).
    casing_faces : list[openmc.Surface]
        The 6 outer planes of the casing.

    Returns
    -------
    list[openmc.Tally]
    """
    import openmc

    faces = openmc.SurfaceFilter(casing_faces)
    tbm = openmc.CellFilter(tbm_cells)

    incident = openmc.Tally(name='tbm_incident_flux')
    incident.filters = [openmc.CellFromFilter([room_cell]),
                        openmc.CellFilter([casing_cell]), faces]
    incident.scores = ['current']

    leakage = openmc.Tally(name='tbm_neutron_leakage')
    leakage.filters = [openmc.CellFromFilter([casing_cell]),
                       openmc.CellFilter([room_cell]), faces]
    leakage.scores = ['current']

    reactions = openmc.Tally(name='tbm_reactions')
    reactions.filters = [tbm]
    reactions.scores = ['absorption'] + list(_NXN_EXTRA)

    residence = openmc.Tally(name='tbm_residence_time')
    residence.filters = [tbm]
    residence.scores = ['inverse-velocity']

    return [incident, leakage, reactions, residence]


def tbm_qois_with_std(sp):
    """
    Compute all TBM_QOIS and their per-run Monte Carlo standard deviations
    from an open ``openmc.StatePoint``.

    Bin errors are combined in quadrature (bins treated as independent; see
    ``util/mc_error.py``).

    Returns
    -------
    tuple[dict[str, float], dict[str, float]]
        (values, standard deviations), keyed by QoI name.
    """
    import numpy as np

    def _partial_current(name):
        # one sign per (cell-from, cell-to, face) bin -> abs per bin, then sum
        t = sp.get_tally(name=name)
        return float(np.abs(t.mean).sum()), quadrature(t.std_dev)

    j_in, s_in = _partial_current('tbm_incident_flux')
    j_out, s_out = _partial_current('tbm_neutron_leakage')

    rx = sp.get_tally(name='tbm_reactions')
    absorption = float(rx.get_values(scores=['absorption']).sum())
    s_abs = quadrature(rx.get_values(scores=['absorption'], value='std_dev'))
    multiplication = float(sum(
        extra * rx.get_values(scores=[score]).sum()
        for score, extra in _NXN_EXTRA.items()))
    s_mult = quadrature(*(extra * rx.get_values(scores=[score], value='std_dev')
                     for score, extra in _NXN_EXTRA.items()))

    res = sp.get_tally(name='tbm_residence_time')
    residence, s_res = float(res.mean.sum()), quadrature(res.std_dev)

    values = {
        'tbm_incident_flux': j_in,
        'tbm_neutron_leakage': j_out,
        'tbm_absorption': absorption,
        'tbm_neutron_multiplication': multiplication,
        'tbm_net_inflow': j_in - j_out,
        'tbm_balance_residual': (j_in - j_out) - (absorption - multiplication),
        'tbm_neutron_residence_time': residence,
    }
    stds = {
        'tbm_incident_flux': s_in,
        'tbm_neutron_leakage': s_out,
        'tbm_absorption': s_abs,
        'tbm_neutron_multiplication': s_mult,
        'tbm_net_inflow': quadrature(s_in, s_out),
        'tbm_balance_residual': quadrature(s_in, s_out, s_abs, s_mult),
        'tbm_neutron_residence_time': s_res,
    }
    return values, stds


def quadrature(*stds):
    """sqrt(sum of squares) of scalars or arrays (independence assumption)."""
    import numpy as np
    return float(np.sqrt(sum(float(np.sum(np.square(s))) for s in stds)))


def tbm_qois_from_statepoint(sp):
    """
    Compute all TBM_QOIS from an open ``openmc.StatePoint``.

    Returns
    -------
    dict[str, float]
    """
    return tbm_qois_with_std(sp)[0]
