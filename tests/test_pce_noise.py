"""Tests for the parametric / MC variance split of quadrature PCE (uq/util/pce_noise.py)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

_uq_dir = os.path.join(os.path.dirname(__file__), '..', 'uq')
if _uq_dir not in sys.path:
    sys.path.insert(0, os.path.abspath(_uq_dir))

import chaospy as cp  # noqa: E402
import easyvvuq as uq  # noqa: E402

from util.pce_noise import decompose, match_runs_to_nodes, pce_noise_tables, term_variables  # noqa: E402


def _sampler(order=1):
    vary = {'a': cp.Uniform(1.0, 3.0), 'b': cp.Normal(0.0, 1.0), 'c': cp.Uniform(-1.0, 1.0)}
    return uq.sampling.PCESampler(vary=vary, polynomial_order=order)


def _f(nodes):
    a, b, c = nodes
    return 10.0 + 2.0 * a + 0.5 * b          # c inert; Var = 4*Var(a) + 0.25 = 4/3 + 1/4


TRUE_VAR = 4.0 / 3.0 + 0.25


def _parts(s):
    nodes = np.asarray(s._nodes)
    psi = np.asarray(s.P(*nodes))
    return nodes, np.asarray(s._weights), psi, term_variables(list(s.P), 3)


def test_term_variables_order1():
    s = _sampler()
    tv = term_variables(list(s.P), 3)
    assert tv[0] == frozenset()
    assert sorted(map(sorted, tv[1:])) == [[0], [1], [2]]


def test_noise_free_matches_truth():
    s = _sampler()
    nodes, w, psi, tv = _parts(s)
    summ, sob = decompose(w, psi, tv, ['a', 'b', 'c'], _f(nodes), np.zeros(nodes.shape[1]))
    assert summ['mean'] == pytest.approx(14.0)
    assert summ['param_std'] ** 2 == pytest.approx(TRUE_VAR)
    assert summ['pce_noise_bias_var'] == 0.0
    s1 = {r['parameter']: r['S1_corrected'] for r in sob}
    assert s1['a'] == pytest.approx((4 / 3) / TRUE_VAR)
    assert s1['c'] == pytest.approx(0.0, abs=1e-12)


def test_bias_correction_unbiased_on_average():
    s = _sampler()
    nodes, w, psi, tv = _parts(s)
    n = nodes.shape[1]
    sigma2 = np.linspace(0.5, 1.5, n)          # heteroscedastic MC noise
    rng = np.random.default_rng(0)
    raw, corr, s1c_c = [], [], []
    for _ in range(4000):
        y = _f(nodes) + rng.normal(0.0, np.sqrt(sigma2))
        summ, sob = decompose(w, psi, tv, ['a', 'b', 'c'], y, sigma2)
        raw.append(summ['pce_std_raw'] ** 2)
        corr.append(summ['param_std'] ** 2)
    assert np.mean(raw) > TRUE_VAR * 1.1                       # noise inflates the PCE variance
    assert np.mean(corr) == pytest.approx(TRUE_VAR, rel=0.03)  # correction removes it
    assert summ['mc_std_per_run'] ** 2 == pytest.approx(np.sum(w * sigma2))


def test_match_runs_to_nodes_shuffled():
    s = _sampler()
    nodes = np.asarray(s._nodes)
    perm = np.random.default_rng(1).permutation(nodes.shape[1])
    idx = match_runs_to_nodes(nodes, nodes.T[perm])
    assert np.array_equal(perm[idx], np.arange(nodes.shape[1]))


def test_pce_noise_tables_from_run_table():
    s = _sampler()
    nodes = np.asarray(s._nodes)
    df = pd.DataFrame(nodes.T, columns=['a', 'b', 'c'])
    df['q'] = _f(nodes)
    df['q_mc_std'] = 0.0
    df = df.sample(frac=1.0, random_state=3)                    # run order != node order
    summary, sobol = pce_noise_tables(s, df, ['q', 'missing'])
    assert list(summary['qoi']) == ['q']
    assert summary.iloc[0]['param_std'] ** 2 == pytest.approx(TRUE_VAR)
    assert set(sobol['parameter']) == {'a', 'b', 'c'}


def test_regression_pce_refused():
    class S:
        _weights = None
    with pytest.raises(ValueError):
        pce_noise_tables(S(), pd.DataFrame(), ['q'])


def test_upper_bound_qoi_not_corrected():
    s = _sampler()
    nodes = np.asarray(s._nodes)
    df = pd.DataFrame(nodes.T, columns=['a', 'b', 'c'])
    df['tbm_net_inflow'] = _f(nodes)
    df['tbm_net_inflow_mc_std'] = 5.0
    summary, sobol = pce_noise_tables(s, df, ['tbm_net_inflow'])
    row = summary.iloc[0]
    assert row['pce_std_raw'] > 0 and np.isnan(row['param_std'])
    assert sobol['S1_corrected'].isna().all() and sobol['S1_raw'].notna().all()
