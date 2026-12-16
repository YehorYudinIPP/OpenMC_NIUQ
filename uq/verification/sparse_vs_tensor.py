"""
Sparse-grid vs tensor-grid vs regression PCE in EasyVVUQ 1.3 / chaospy 4.3.2,
with the OpenMC_NIUQ input distributions (4 normal, 1 uniform).

Test functions with closed-form mean / variance / Sobol indices:
  F1  exact in the p=2 basis: 1 + sum a_i z_i + sum b_i (z_i^2-1) + sum c_ij z_i z_j
  F2  multiplicative exp(sum c_i z_i)  (all interaction orders, smooth)
        F2-real : c chosen like the TBR (5.6 % rel. std: packing/density/graphite)
        F2-hard : strong nonlinearity, c = 0.5 .. 0.05
Noise test: F2-real with 1 % relative Gaussian noise per run (TBR MC level).

Result 2026-12-16 (EasyVVUQ 1.3, chaospy 4.3.2): sparse grids are exact or
accurate without noise but amplify MC noise through negative weights (noise
gain sparse Gauss p=2: 404 vs tensor 0.17); Clenshaw-Curtis puts normal inputs
at +-8.2 sigma and fails; regression p=2 (42 runs) is the cheap alternative.
Run:  cd uq && python verification/sparse_vs_tensor.py   (~3 min)
"""
import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
UQ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, UQ)
os.chdir(UQ)
import chaospy as cp  # noqa: E402
import easyvvuq as uq  # noqa: E402
import yaml  # noqa: E402
from easyvvuq_openmc import define_parameter_distributions  # noqa: E402

vary = define_parameter_distributions(yaml.safe_load(open("config/model_config.yaml")))
names = list(vary)
d = len(names)
mu = np.array([float(cp.E(vary[n])) for n in names])
sd = np.array([float(cp.Std(vary[n])) for n in names])
is_unif = np.array(["Uniform" in type(vary[n]).__name__ for n in names])
SHORT = {n: n.split("_")[-1] if "li6" not in n else "li6" for n in names}
SHORT = {n: s for n, s in zip(names, ["graphite", "radius", "packing", "density", "li6"])}

CONFIGS = [
    ("tensor Gauss p=2 (current)", dict(polynomial_order=2)),
    ("sparse Gauss p=2", dict(polynomial_order=2, sparse=True)),
    ("sparse Gauss p=3", dict(polynomial_order=3, sparse=True)),
    ("sparse Clenshaw-Curtis p=2", dict(polynomial_order=2, sparse=True, rule="C")),
    ("sparse Genz-Keister p=2", dict(polynomial_order=2, sparse=True, rule="genz_keister_24", growth=True)),
    ("regression p=2 (2x terms)", dict(polynomial_order=2, regression=True)),
]


def zs(nodes):
    return (nodes - mu[:, None]) / sd[:, None]


# ---------------- exact references ----------------
def ref_F1(a, b, c):
    vz2 = np.where(is_unif, 0.8, 2.0)
    V1 = a ** 2 + b ** 2 * vz2
    V = V1.sum() + sum(v ** 2 for v in c.values())
    S1 = V1 / V
    S2 = {k: v ** 2 / V for k, v in c.items()}
    ST = S1.copy()
    for (i, j), v in c.items():
        ST[i] += v ** 2 / V
        ST[j] += v ** 2 / V
    return dict(mean=1.0, var=V, S1=S1, ST=ST, S2=S2)


def F1(a, b, c):
    def f(z):
        y = 1 + a @ z + b @ (z ** 2 - 1)
        for (i, j), v in c.items():
            y = y + v * z[i] * z[j]
        return y
    return f


def moments_exp(c):
    m1 = np.empty(d)
    m2 = np.empty(d)
    for i in range(d):
        if is_unif[i]:
            s = np.sqrt(3) * c[i]
            m1[i] = np.sinh(s) / s if s else 1.0
            m2[i] = np.sinh(2 * s) / (2 * s) if s else 1.0
        else:
            m1[i] = np.exp(c[i] ** 2 / 2)
            m2[i] = np.exp(2 * c[i] ** 2)
    return m1, m2


def ref_F2(c):
    m1, m2 = moments_exp(c)
    V = np.prod(m2) - np.prod(m1 ** 2)
    vi = m2 - m1 ** 2

    def Vu(u):
        return np.prod([vi[i] if i in u else m1[i] ** 2 for i in range(d)])

    S1 = np.array([Vu({i}) for i in range(d)]) / V
    S2 = {(i, j): Vu({i, j}) / V for i, j in itertools.combinations(range(d), 2)}
    ST = np.array([1 - (m1[i] ** 2 * np.prod(np.delete(m2, i)) - np.prod(m1 ** 2)) / V
                   for i in range(d)])
    return dict(mean=np.prod(m1), var=V, S1=S1, ST=ST, S2=S2)


def F2(c):
    return lambda z: np.exp(c @ z)


# ---------------- PCE via EasyVVUQ ----------------
def build(cfg):
    return uq.sampling.PCESampler(vary=vary, **cfg)


def analyse(sampler, y):
    df = pd.DataFrame({("y", 0): y})
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    r = uq.analysis.PCEAnalysis(sampler=sampler, qoi_cols=["y"]).analyse(df)
    g = lambda k, n: float(np.ravel(r.raw_data[k]["y"][n])[0])
    S2 = {}
    for i, j in itertools.combinations(range(d), 2):
        S2[(i, j)] = float(np.ravel(r.raw_data["sobols_second"]["y"][names[i]][j])[0])
    return dict(mean=float(r.describe("y", "mean")), var=float(r.describe("y", "std")) ** 2,
                S1=np.array([g("sobols_first", n) for n in names]),
                ST=np.array([g("sobols_total", n) for n in names]), S2=S2)


def errors(est, ref):
    return dict(mean=abs(est["mean"] - ref["mean"]) / abs(ref["mean"]),
                var=abs(est["var"] - ref["var"]) / ref["var"],
                S1=np.max(np.abs(est["S1"] - ref["S1"])),
                ST=np.max(np.abs(est["ST"] - ref["ST"])),
                S2=max(abs(est["S2"][k] - ref["S2"][k]) for k in ref["S2"]))


def noise_gain(sampler):
    """Expected noise bias in the PCE variance per unit run noise variance:
    sum_{k>=1} Var(c_k)/sigma^2  (sum_i w_i^2 psi_k^2 for quadrature, trace(A^T A)^-1 for regression)."""
    X = np.asarray(sampler._nodes)
    # Evaluate the whole basis at once: single terms of a numpoly array list only
    # the variables they use, so p(*X) per term would bind the wrong inputs.
    Psi = np.asarray(sampler.P(*X), dtype=float)                          # (K, N)
    if sampler._weights is None:
        A = Psi.T
        cov = np.linalg.pinv(A.T @ A)
        return float(np.trace(cov) - cov[0, 0])
    w = np.asarray(sampler._weights)
    return float(((w ** 2)[None, :] * Psi[1:] ** 2).sum())


a = np.array([3.0, 1.0, 0.5, 2.0, 0.2])
b = np.array([0.5, 0.0, 1.0, 0.3, 0.0])
cpair = {(2, 3): 1.5, (0, 3): 0.7, (1, 4): 0.4}
c_real = np.array([0.0056, 0.0, 0.0516, 0.0210, 0.0])   # TBR-like, ~5.6 % rel. std
c_hard = np.array([0.5, 0.3, 0.2, 0.1, 0.05])
tests = [("F1 exact-in-basis", F1(a, b, cpair), ref_F1(a, b, cpair)),
         ("F2-real (TBR-like)", F2(c_real), ref_F2(c_real)),
         ("F2-hard", F2(c_hard), ref_F2(c_hard))]

rows = []
samplers = {}
for label, cfg in CONFIGS:
    t = time.time()
    s = build(cfg)
    samplers[label] = s
    X = np.asarray(s._nodes)
    w = s._weights
    row = dict(config=label, runs=s.n_samples, basis=len(s.P),
               neg_w=("-" if w is None else int((np.asarray(w) < 0).sum())),
               sum_abs_w=("-" if w is None else round(float(np.abs(w).sum()), 2)),
               noise_gain=round(noise_gain(s), 2))
    for tname, f, ref in tests:
        e = errors(analyse(s, f(zs(X))), ref)
        for k, v in e.items():
            row[f"{tname}|{k}"] = v
    rows.append(row)
    print(f"built+tested {label}: {s.n_samples} runs ({time.time()-t:.1f}s)", flush=True)

df = pd.DataFrame(rows).set_index("config")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
print("\n=== Design ===")
print(df[["runs", "basis", "neg_w", "sum_abs_w", "noise_gain"]])
for tname, _, ref in tests:
    print(f"\n=== {tname}: errors (mean/var relative; S1/ST/S2 max absolute) ===")
    sub = df[[c for c in df.columns if c.startswith(tname + "|")]]
    sub.columns = [c.split("|")[1] for c in sub.columns]
    print(sub.map(lambda v: f"{v:.1e}"))

# ---------------- noise test: F2-real + 1 % relative noise ----------------
ref = ref_F2(c_real)
print(f"\n=== Noise: F2-real, 1 % rel. noise per run, 200 noise draws ===")
print(f"exact: rel.std {np.sqrt(ref['var'])/ref['mean']*100:.3f} %, S1 packing {ref['S1'][2]:.4f}, "
      f"density {ref['S1'][3]:.4f}")
rng = np.random.default_rng(1)
out = []
for label, s in samplers.items():
    X = np.asarray(s._nodes)
    y0 = F2(c_real)(zs(X))
    est = [analyse(s, y0 * (1 + 0.01 * rng.standard_normal(y0.size))) for _ in range(200)]
    relstd = np.array([np.sqrt(e["var"]) / e["mean"] * 100 for e in est])
    sp = np.array([e["S1"][2] for e in est])
    sdn = np.array([e["S1"][3] for e in est])
    out.append(dict(config=label, runs=s.n_samples,
                    relstd_mean=relstd.mean(), relstd_sd=relstd.std(),
                    S1_packing_mean=sp.mean(), S1_packing_sd=sp.std(),
                    S1_density_mean=sdn.mean(), S1_density_sd=sdn.std()))
    print(f"  done {label}", flush=True)
print(pd.DataFrame(out).set_index("config").round(4))
