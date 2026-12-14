"""
mc_error.py - per-run Monte Carlo (statistical) errors of the QoIs.

Every OpenMC run writes, next to each QoI ``q``, the column ``q_mc_std``: the
1-sigma statistical uncertainty of that run's tally estimate (same units as
``q``), from OpenMC's batch statistics.

* QoIs read from a single tally bin (TBR, total flux, inner flux, heating)
  get OpenMC's exact standard deviation.
* QoIs that sum several bins (TBM currents over 6 faces, TBM reactions and
  residence time over all TBM cells) treat the bins as independent: OpenMC
  does not store bin-to-bin covariances.  This is an approximation;
  positively correlated bins (one neutron scoring in many pebbles) make it a
  lower estimate.
* Differences of correlated tallies (net inflow = incident - leakage,
  balance residual) get an UPPER BOUND: most neutrons that enter the TBM
  also leave it, so incident and leakage are strongly positively
  correlated and var(in - out) << var(in) + var(out).  Their noise fraction
  is not meaningful (checked: ~50 instead of <= 1).

At campaign level, ``noise_summary`` compares the per-run MC variance with
the run-to-run (ensemble) variance of each QoI.  ``noise_variance_fraction``
~ 1 means the spread across runs is Monte Carlo noise, ~ 0 means it is driven
by the uncertain inputs.  Sobol indices of QoIs with a large fraction are not
meaningful.
"""

import numpy as np

MC_STD_SUFFIX = '_mc_std'

# Above this fraction of the ensemble variance, a QoI is flagged as
# noise-dominated in the campaign log.
NOISE_WARNING_FRACTION = 0.25

# How each QoI's MC std is obtained (default: 'exact').
STD_EXACT = 'exact (single bin)'
STD_SUM = 'sum of bins, independence assumed'
STD_UPPER = 'difference of correlated tallies, upper bound'
STD_RATIO = 'ratio, errors combined as independent'
STD_METHOD = {
    'tbm_incident_flux': STD_SUM,
    'tbm_neutron_leakage': STD_SUM,
    'tbm_absorption': STD_SUM,
    'tbm_neutron_multiplication': STD_SUM,
    'tbm_neutron_residence_time': STD_SUM,
    'tbm_net_inflow': STD_UPPER,
    'tbm_balance_residual': STD_UPPER,
    'tbr_local': STD_RATIO,
}


def std_method(qoi):
    """How the MC std of *qoi* is computed (see module docstring)."""
    return STD_METHOD.get(qoi, STD_EXACT)


def mc_std_columns(qois):
    """Names of the MC standard-deviation columns for *qois*."""
    return [f"{q}{MC_STD_SUFFIX}" for q in qois]


def noise_summary(df, qois):
    """
    Per-QoI comparison of Monte Carlo noise with the ensemble spread.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per run with columns ``q`` and ``q_mc_std`` for each QoI
        (flattened collation result).
    qois : list[str]

    Returns
    -------
    pandas.DataFrame
        Columns: qoi, n_runs, ensemble_mean, ensemble_std,
        median_mc_std, median_mc_rel_err, max_mc_rel_err,
        noise_variance_fraction, std_method.  The fraction is NaN where the
        MC std is only an upper bound.
    """
    import pandas as pd

    rows = []
    for q in qois:
        col = f"{q}{MC_STD_SUFFIX}"
        if q not in df or col not in df:
            continue
        values = pd.to_numeric(df[q], errors='coerce')
        mc_std = pd.to_numeric(df[col], errors='coerce')
        ok = values.notna() & mc_std.notna()
        values, mc_std = values[ok], mc_std[ok]
        if len(values) == 0:
            continue
        ens_mean = float(values.mean())
        ens_var = float(values.var(ddof=1)) if len(values) > 1 else float('nan')
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = (mc_std / values.abs()).replace([np.inf, -np.inf], np.nan)
            fraction = float((mc_std ** 2).mean() / ens_var) if ens_var > 0 else float('nan')
        if std_method(q) == STD_UPPER:
            fraction = float('nan')
        rows.append({
            'qoi': q,
            'n_runs': int(len(values)),
            'ensemble_mean': ens_mean,
            'ensemble_std': float(np.sqrt(ens_var)) if ens_var == ens_var else float('nan'),
            'median_mc_std': float(mc_std.median()),
            'median_mc_rel_err': float(rel.median()),
            'max_mc_rel_err': float(rel.max()),
            'noise_variance_fraction': fraction,
            'std_method': std_method(q),
        })
    return pd.DataFrame(rows)
