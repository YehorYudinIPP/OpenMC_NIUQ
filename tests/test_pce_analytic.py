"""
Verification of the PCE library path (EasyVVUQ PCESampler/PCEAnalysis + chaospy)
against the Ishigami function, whose mean, variance and Sobol indices are known
in closed form.

    Y = sin(x1) + a sin^2(x2) + b x3^4 sin(x1),  x_i ~ U(-pi, pi) iid,  a = 7, b = 0.1

Partial variances (Ishigami & Homma 1990; Sobol' & Levitan 1999):
    V1  = 1/2 (1 + b pi^4 / 5)^2
    V2  = a^2 / 8
    V13 = b^2 pi^8 (1/18 - 1/50)
    V   = V1 + V2 + V13 = a^2/8 + b pi^4/5 + b^2 pi^8/18 + 1/2
    E[Y] = a / 2
All other partial variances (V3, V12, V23, V123) are zero.

The function is not a polynomial, so the PCE converges with order p; the
tests check the converged values (p = 10, 1331 quadrature points) and that the
error decreases with p. The same calls are used as in uq/easyvvuq_openmc.py.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("chaospy")
uq = pytest.importorskip("easyvvuq")

A, B = 7.0, 0.1
PARAMS = ("x1", "x2", "x3")

V1 = 0.5 * (1.0 + B * np.pi ** 4 / 5.0) ** 2
V2 = A ** 2 / 8.0
V13 = B ** 2 * np.pi ** 8 * (1.0 / 18.0 - 1.0 / 50.0)
VAR = V1 + V2 + V13
MEAN = A / 2.0

EXACT_S1 = {"x1": V1 / VAR, "x2": V2 / VAR, "x3": 0.0}
EXACT_ST = {"x1": (V1 + V13) / VAR, "x2": V2 / VAR, "x3": V13 / VAR}
EXACT_S2 = {("x1", "x2"): 0.0, ("x1", "x3"): V13 / VAR, ("x2", "x3"): 0.0}


def ishigami(x1, x2, x3):
    return np.sin(x1) + A * np.sin(x2) ** 2 + B * x3 ** 4 * np.sin(x1)


def run_pce(order):
    """Sample, evaluate Ishigami at the quadrature nodes, analyse; return (sampler, results)."""
    vary = {p: cp.Uniform(-np.pi, np.pi) for p in PARAMS}
    sampler = uq.sampling.PCESampler(vary=vary, polynomial_order=order)
    nodes = np.asarray(sampler._nodes)                 # shape (d, N), order of `vary`
    y = ishigami(*nodes)
    df = pd.DataFrame({("y", 0): y})
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = uq.analysis.PCEAnalysis(sampler=sampler, qoi_cols=["y"]).analyse(df)
    return sampler, res


def _s(res, kind, p):
    return float(np.ravel(res.raw_data[kind]["y"][p])[0])


def _s2(res, p, q):
    return float(np.ravel(res.raw_data["sobols_second"]["y"][p][PARAMS.index(q)])[0])


def _max_sobol_error(res):
    errs = [abs(_s(res, "sobols_first", p) - EXACT_S1[p]) for p in PARAMS]
    errs += [abs(_s(res, "sobols_total", p) - EXACT_ST[p]) for p in PARAMS]
    return max(errs)


@pytest.fixture(scope="module")
def converged():
    return run_pce(10)


def test_reference_values_by_monte_carlo():
    """Independent check of the closed-form reference (not of the library)."""
    rng = np.random.default_rng(12345)
    x = rng.uniform(-np.pi, np.pi, size=(3, 2_000_000))
    y = ishigami(*x)
    se_mean = y.std() / np.sqrt(y.size)
    assert abs(y.mean() - MEAN) < 5 * se_mean
    assert y.var() == pytest.approx(VAR, rel=5e-3)
    assert VAR == pytest.approx(13.844588, rel=1e-6)          # published value
    assert EXACT_S1["x1"] == pytest.approx(0.3139, abs=1e-4)
    assert EXACT_S1["x2"] == pytest.approx(0.4424, abs=1e-4)
    assert EXACT_ST["x3"] == pytest.approx(0.2437, abs=1e-4)


def test_quadrature_size(converged):
    sampler, _ = converged
    assert sampler.n_samples == 11 ** 3


def test_moments_converged(converged):
    _, res = converged
    assert float(res.describe("y", "mean")) == pytest.approx(MEAN, rel=1e-8)
    assert float(res.describe("y", "std")) ** 2 == pytest.approx(VAR, rel=1e-4)


@pytest.mark.parametrize("p", PARAMS)
def test_first_order_sobol_converged(converged, p):
    _, res = converged
    assert _s(res, "sobols_first", p) == pytest.approx(EXACT_S1[p], abs=1e-4)


@pytest.mark.parametrize("p", PARAMS)
def test_total_sobol_converged(converged, p):
    _, res = converged
    assert _s(res, "sobols_total", p) == pytest.approx(EXACT_ST[p], abs=1e-4)


@pytest.mark.parametrize("pair", sorted(EXACT_S2))
def test_second_order_sobol_converged(converged, pair):
    _, res = converged
    p, q = pair
    assert _s2(res, p, q) == pytest.approx(EXACT_S2[pair], abs=1e-4)
    assert _s2(res, q, p) == pytest.approx(EXACT_S2[pair], abs=1e-4)   # symmetric


def test_variance_shares_sum_to_one(converged):
    """S1 + S2 terms add up to 1 (no third-order term in Ishigami)."""
    _, res = converged
    total = sum(_s(res, "sobols_first", p) for p in PARAMS)
    total += sum(_s2(res, p, q) for p, q in EXACT_S2)
    assert total == pytest.approx(1.0, abs=1e-4)


def test_sobol_error_decreases_with_order(converged):
    errors = [_max_sobol_error(run_pce(order)[1]) for order in (4, 6, 8)]
    errors.append(_max_sobol_error(converged[1]))
    assert all(e2 < e1 for e1, e2 in zip(errors, errors[1:])), errors
    assert errors[-1] < 1e-4
