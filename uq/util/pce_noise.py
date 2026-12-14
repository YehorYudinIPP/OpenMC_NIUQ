"""
pce_noise.py - split a quadrature-PCE result into parametric and Monte Carlo variance.

Each run i returns Y_i = f(x_i) + eps_i with MC noise variance s2_i (the
run's ``<qoi>_mc_std`` squared; independent seeds per run).  Pseudo-spectral
PCE estimates the coefficients by quadrature,

    c_k = sum_i w_i psi_k(x_i) Y_i          (psi_k orthonormal),

so the noise enters every coefficient with variance

    v_k = sum_i w_i^2 psi_k(x_i)^2 s2_i ,

and the PCE variance sum_{k>=1} c_k^2 is biased up by B = sum_{k>=1} v_k
(in expectation).  This module removes that bias:

    V_param   = sum_{k>=1} c_k^2 - B                       (parametric variance)
    V_j       = sum_{k in K_j} (c_k^2 - v_k)               (first order, K_j = terms in x_j only)
    V_Tj      = sum_{k: x_j in k} (c_k^2 - v_k)            (total order)
    sigma2_MC = sum_i w_i s2_i                             (E_x[MC variance of one run])
    eta       = sigma2_MC / (V_param + sigma2_MC)          (MC share of a single run's spread)

The standard deviation of the bias-corrected V_param under the noise
(Gaussian noise: Var(c_k^2) = 4 c_k^2 v_k + 2 v_k^2) is reported as
``var_param_noise_std``.  Corrected Sobol indices are clipped at 0.
"""

import numpy as np


def term_variables(polynomials, n_dims):
    """
    For each PCE term, the frozenset of input indices it depends on.

    chaospy/numpoly polynomials list only the variables they use
    (``names`` = ('q0', 'q2', ...)); exponent columns follow ``names``, and
    terms with zero coefficient are ignored.
    """
    out = []
    for poly in polynomials:
        exps = np.atleast_2d(np.asarray(poly.exponents))
        coefs = np.array([float(np.asarray(c, float).ravel()[0]) for c in poly.coefficients])
        keep = np.abs(coefs) > 1e-12 * max(float(np.abs(coefs).max()), 1e-300)
        idx = [int(str(n).lstrip('q')) for n in poly.names]
        used = set()
        for col, j in enumerate(idx):
            if col < exps.shape[1] and np.any(exps[keep, col] > 0):
                used.add(j)
        out.append(frozenset(j for j in used if j < n_dims))
    return out


def decompose(weights, psi, term_vars, param_names, y, s2):
    """
    Bias-corrected variance decomposition of one QoI.

    Parameters
    ----------
    weights : (N,) quadrature weights (sum 1)
    psi : (K, N) orthonormal polynomials at the nodes (psi[0] = 1)
    term_vars : list of K frozensets (inputs each term depends on)
    param_names : list of d input names (index order of term_vars)
    y, s2 : (N,) run values and MC variances

    Returns
    -------
    (summary_dict, sobol_rows)
    """
    w = np.asarray(weights, float)
    psi = np.asarray(psi, float)
    y = np.asarray(y, float)
    s2 = np.asarray(s2, float)
    c = psi @ (w * y)
    v = (psi ** 2) @ (w ** 2 * s2)
    higher = [k for k, tv in enumerate(term_vars) if tv]
    c2 = c ** 2
    var_raw = float(np.sum(c2[higher]))
    bias = float(np.sum(v[higher]))
    var_param = max(var_raw - bias, 0.0)
    var_param_sd = float(np.sqrt(np.sum(4 * c2[higher] * v[higher] + 2 * v[higher] ** 2)))
    mc_var = float(np.sum(w * s2))
    mean = float(c[0] * (psi[0, 0] if psi[0, 0] != 0 else 1.0))
    eta = mc_var / (var_param + mc_var) if (var_param + mc_var) > 0 else float('nan')

    sobol = []
    for j, name in enumerate(param_names):
        first = [k for k in higher if term_vars[k] == frozenset([j])]
        total = [k for k in higher if j in term_vars[k]]
        s1_raw = float(np.sum(c2[first]) / var_raw) if var_raw > 0 else float('nan')
        st_raw = float(np.sum(c2[total]) / var_raw) if var_raw > 0 else float('nan')
        v1 = max(float(np.sum(c2[first] - v[first])), 0.0)
        vt = max(float(np.sum(c2[total] - v[total])), 0.0)
        sobol.append({
            'parameter': name,
            'S1_raw': s1_raw,
            'S1_corrected': v1 / var_param if var_param > 0 else float('nan'),
            'ST_raw': st_raw,
            'ST_corrected': vt / var_param if var_param > 0 else float('nan'),
            'noise_in_V1': float(np.sum(v[first])),
        })

    summary = {
        'mean': mean,
        'pce_std_raw': float(np.sqrt(var_raw)),
        'pce_noise_bias_var': bias,
        'param_std': float(np.sqrt(var_param)),
        'param_rel_std': float(np.sqrt(var_param) / abs(mean)) if mean else float('nan'),
        'param_var_noise_std': var_param_sd,
        'mc_std_per_run': float(np.sqrt(mc_var)),
        'mc_rel_std_per_run': float(np.sqrt(mc_var) / abs(mean)) if mean else float('nan'),
        'mc_share_single_run_eta': eta,
        'noise_share_of_pce_var': bias / var_raw if var_raw > 0 else float('nan'),
        'param_to_mc_std_ratio': float(np.sqrt(var_param / mc_var)) if mc_var > 0 else float('nan'),
    }
    return summary, sobol


def match_runs_to_nodes(nodes, run_inputs):
    """
    Index of the run for every quadrature node (nearest run in inputs
    scaled by the node spread).  *nodes*: (d, N); *run_inputs*: (N, d).
    """
    nodes = np.asarray(nodes, float)
    runs = np.asarray(run_inputs, float)
    scale = np.ptp(nodes, axis=1)
    scale[scale == 0] = 1.0
    d = ((runs[None, :, :] - nodes.T[:, None, :]) / scale) ** 2
    idx = np.argmin(d.sum(axis=2), axis=1)
    if len(set(idx.tolist())) != len(idx):
        raise ValueError("runs do not map one-to-one onto the quadrature nodes")
    return idx


def pce_noise_tables(sampler, run_table, qois):
    """
    Bias-corrected parametric/MC decomposition for an EasyVVUQ PCESampler
    (projection variant) and the per-run table (``campaign_runs_<uid>.csv``).

    Returns ``(summary_df, sobol_df)``; raises ValueError for regression PCE.
    """
    import pandas as pd
    from util.mc_error import MC_STD_SUFFIX, STD_UPPER, std_method

    if getattr(sampler, '_weights', None) is None:
        raise ValueError("noise decomposition needs quadrature (projection) PCE")
    names = list(sampler.vary.get_keys())
    nodes = np.asarray(sampler._nodes, float)
    weights = np.asarray(sampler._weights, float)
    df = run_table if isinstance(run_table, pd.DataFrame) else pd.read_csv(run_table)
    order = match_runs_to_nodes(nodes, df[names].to_numpy(float))
    df = df.iloc[order].reset_index(drop=True)
    psi = np.asarray(sampler.P(*nodes), float)
    tvars = term_variables(list(sampler.P), len(names))

    rows, sob = [], []
    for q in qois:
        col = f"{q}{MC_STD_SUFFIX}"
        if q not in df or col not in df:
            continue
        summary, sobol = decompose(weights, psi, tvars, names,
                                   df[q].to_numpy(float), df[col].to_numpy(float) ** 2)
        if std_method(q) == STD_UPPER:
            # MC std is only an upper bound: subtracting it is meaningless
            for key in ('pce_noise_bias_var', 'param_std', 'param_rel_std',
                        'param_var_noise_std', 'mc_share_single_run_eta',
                        'noise_share_of_pce_var', 'param_to_mc_std_ratio'):
                summary[key] = float('nan')
            for r in sobol:
                r['S1_corrected'] = r['ST_corrected'] = r['noise_in_V1'] = float('nan')
        rows.append({'qoi': q, **summary, 'std_method': std_method(q)})
        sob.extend({'qoi': q, **r} for r in sobol)
    return pd.DataFrame(rows), pd.DataFrame(sob)
