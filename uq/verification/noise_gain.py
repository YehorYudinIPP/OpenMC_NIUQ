"""
Noise amplification of PCE designs for the OpenMC_NIUQ inputs: expected bias of
the PCE variance per unit MC noise variance of one run,
  quadrature: sum_{k>=1} sum_i w_i^2 psi_k(x_i)^2 ;  regression: trace((A^T A)^-1) - [0,0].
Also prints the most extreme node (in standard deviations) per input.
Result 2026-12-16: tensor Gauss p=2 0.17, sparse Gauss p=2 404, sparse Gauss p=3
2390, sparse Clenshaw-Curtis p=2 1.1 (nodes at -8.2 sigma), Genz-Keister p=2 12.8,
regression p=2 0.92.
Run:  cd uq && python verification/noise_gain.py
"""
import os,sys,warnings; warnings.filterwarnings("ignore")
UQ=os.path.abspath(os.path.join(os.path.dirname(__file__),"..")); sys.path.insert(0,UQ); os.chdir(UQ)
import numpy as np, yaml, easyvvuq as uq, chaospy as cp
from easyvvuq_openmc import define_parameter_distributions
vary=define_parameter_distributions(yaml.safe_load(open("config/model_config.yaml")))
CONFIGS=[("tensor Gauss p=2",dict(polynomial_order=2)),("sparse Gauss p=2",dict(polynomial_order=2,sparse=True)),
 ("sparse Gauss p=3",dict(polynomial_order=3,sparse=True)),("sparse CC p=2",dict(polynomial_order=2,sparse=True,rule="C")),
 ("sparse Genz-Keister p=2",dict(polynomial_order=2,sparse=True,rule="genz_keister_24",growth=True)),
 ("regression p=2",dict(polynomial_order=2,regression=True))]
for lab,cfg in CONFIGS:
    s=uq.sampling.PCESampler(vary=vary,**cfg); X=np.asarray(s._nodes)
    Psi=np.asarray(s.P(*X),dtype=float)            # (K,N)
    if s._weights is None:
        A=Psi.T; cov=np.linalg.inv(A.T@A); g=np.trace(cov)-cov[0,0]
    else:
        w=np.asarray(s._weights); g=((w**2)*Psi[1:]**2).sum()
    lo=[float(X[i].min()-cp.E(vary[n]))/float(cp.Std(vary[n])) for i,n in enumerate(vary)]
    print(f"{lab:26s} N={s.n_samples:4d}  noise gain={g:8.3f}  min node (z) per input={np.round(lo,1)}")
