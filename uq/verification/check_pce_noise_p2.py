"""
Pre-start check (2026-12-16): does util/pce_noise.py work with the p=2 tensor
PCE of the 243-run campaign?  Fake campaign, no OpenMC:

- the real input distributions (config/model_config.yaml), PCESampler(p=2) -> 243 nodes
- TBR-like QoI  y = 4e-6 (1 + 0.05 z_pack + 0.02 z_dens + 0.01 z_pack z_dens)
  (z = node standardised by the node spread), 1 % relative Gaussian noise per run,
  <qoi>_mc_std = 1 % of y
- rows shuffled, to exercise the run -> node matching
- then pce_noise_tables(), exactly as the campaign driver calls it

Run from anywhere:  conda activate openmc-env && python check_pce_noise_p2.py
"""
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")
UQ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, UQ)
os.chdir(UQ)

import easyvvuq as uq  # noqa: E402
from easyvvuq_openmc import define_parameter_distributions  # noqa: E402
from util.pce_noise import pce_noise_tables  # noqa: E402

vary = define_parameter_distributions(yaml.safe_load(open("config/model_config.yaml")))
s = uq.sampling.PCESampler(vary=vary, polynomial_order=2)
X = np.asarray(s._nodes)
names = list(vary)
print(f"{s.n_samples} nodes, {len(s.P)} basis terms")

z = {n: (X[i] - X[i].mean()) / X[i].std() for i, n in enumerate(names)}
pack, dens = names[2], names[3]
y = 4e-6 * (1 + 0.05 * z[pack] + 0.02 * z[dens] + 0.01 * z[pack] * z[dens])
noisy = y * (1 + 0.01 * np.random.default_rng(0).standard_normal(y.size))

df = pd.DataFrame({n: X[i] for i, n in enumerate(names)})
df["run_id"] = np.arange(1, y.size + 1)
df["tritium_production_rate"] = noisy
df["tritium_production_rate_mc_std"] = 0.01 * y
df = df.sample(frac=1, random_state=3)

with tempfile.TemporaryDirectory() as tmp:
    table = os.path.join(tmp, "campaign_runs_fake.csv")
    df.to_csv(table, index=False)
    summary, sobol = pce_noise_tables(s, table, ["tritium_production_rate"])

# Expected values with this z scaling: 3-point Gauss nodes have spread sqrt(2) sigma
# (normal) and 1.095 sigma (uniform), so the effective coefficients are
# packing 0.05*0.913, density 0.02/sqrt(2), interaction 0.01*0.913/sqrt(2).
cp_, cd_, ci_ = 0.05 * 0.9129, 0.02 / np.sqrt(2), 0.01 * 0.9129 / np.sqrt(2)
V = cp_ ** 2 + cd_ ** 2 + ci_ ** 2
print(f"expected: param rel std {np.sqrt(V):.4f}, S1 packing {cp_**2/V:.3f}, "
      f"S1 density {cd_**2/V:.3f}, interaction share {ci_**2/V:.3f}, MC rel std 0.0100")
print(summary.T.to_string())
print(sobol.to_string())
