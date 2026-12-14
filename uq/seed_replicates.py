"""
seed_replicates.py - statistical-noise estimate from seed-only replicates.

Runs the OpenMC model N times at the NOMINAL inputs (every uncertain
parameter at its mean) with independent random seeds, and compares the
replicate-to-replicate spread of each QoI with the per-run Monte Carlo error
that OpenMC reports.

What is varied (``--vary``):

* ``both`` (default): OpenMC transport seed AND pebble-packing seed.  The
  replicate spread is the COMPOUND statistical noise of one campaign run:
  MC transport noise + random pebble placement (the noise term that a
  per-run-seeded campaign actually contains).
* ``openmc``: transport seed only, one fixed pebble layout -> pure MC noise.
* ``pebble``: packing seed only, one transport seed.  Each run's transport
  noise is still present (different geometry = different histories).

Per QoI the summary reports the replicate std (with a chi-square 95 %
interval), the RMS of OpenMC's internal per-run std, their variance ratio,
and the excess variance (replicate variance minus mean internal variance).
With ``--vary both`` the excess estimates the pebble-packing variance plus
any underestimation of OpenMC's internal error (e.g. bin correlations
neglected for summed tallies); with 8 replicates it is only resolved when it
is comparable to the MC variance or larger.

Outputs, in ``seed_replicates_<timestamp>_<random>/`` (the study UID):

* ``run_<i>/``                       config.yaml, OpenMC files, results.csv, openmc.log
* ``replicate_runs_<uid>.csv``       one row per replicate (seeds, QoIs, MC stds); rewritten
                                     after every finished run (partial results)
* ``compound_noise_<uid>.csv``       per-QoI noise estimate (``estimate_type`` column)
* ``provenance_<uid>.json`` / ``model_config_<uid>.yaml``

Usage (from ``uq/``)::

    python seed_replicates.py --config config/model_config.yaml \\
        --n-replicates 8 --particles 400000 --n-workers 2
"""

import argparse
import concurrent.futures
import copy
import datetime
import os
import subprocess
import sys
import tempfile
import threading
import types

import numpy as np
import yaml

from util.mc_error import MC_STD_SUFFIX, STD_UPPER, std_method
from util.provenance import save_campaign_provenance
from util.seeding import SEED_COLUMNS, derive_run_seeds, draw_master_seed
from util.utils import get_openmc_python

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_SCRIPT = os.path.join(_HERE, 'openmc_model_run.py')

ESTIMATE_TYPES = {
    'both': 'compound statistical noise (MC transport + pebble packing)',
    'openmc': 'MC transport noise (fixed pebble layout)',
    'pebble': 'pebble-packing variability (+ MC transport noise)',
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def nominal_inputs(config, prefix=()):
    """``{dot.path: mean}`` for every uncertain parameter (dict with 'mean')."""
    out = {}
    for key, value in (config or {}).items():
        if isinstance(value, dict):
            if 'mean' in value:
                out['.'.join(prefix + (key,))] = value['mean']
            else:
                out.update(nominal_inputs(value, prefix + (key,)))
    return out


def replicate_seeds(master_seed, index, vary):
    """
    ``(openmc_seed, pebble_seed)`` of replicate *index*.

    The varied seed(s) come from replicate *index*'s stream; a seed held
    fixed comes from replicate 0's stream, so it is the same in all runs.
    """
    seeds = derive_run_seeds(master_seed, index)
    fixed = derive_run_seeds(master_seed, 0)
    if vary == 'both':
        return seeds
    if vary == 'openmc':
        return seeds[0], fixed[1]
    if vary == 'pebble':
        return fixed[0], seeds[1]
    raise ValueError(f"vary must be one of {sorted(ESTIMATE_TYPES)}, got {vary!r}")


def replicate_config(config, master_seed, index, vary, particles=None, batches=None):
    """Config of replicate *index*: nominal inputs, its seeds, history count."""
    cfg = copy.deepcopy(config)
    sim = cfg.setdefault('simulation', {})
    geo = cfg.setdefault('geometry', {})
    openmc_seed, pebble_seed = replicate_seeds(master_seed, index, vary)
    sim['seed'] = openmc_seed
    sim['seed_mode'] = 'fixed'          # this file is one run, its seed is final
    sim['master_seed'] = int(master_seed)
    sim['run_index'] = int(index)
    geo['pebble_seed'] = pebble_seed
    if particles:
        sim['particles'] = int(particles)
    if batches:
        sim['batches'] = int(batches)
    return cfg


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def compound_noise_summary(df, qois, vary='both'):
    """
    Per-QoI noise estimate from seed-only replicates.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per replicate with ``q`` and ``q_mc_std`` columns.
    qois : list[str]
    vary : str
        Which seeds were varied (sets ``estimate_type``).

    Returns
    -------
    pandas.DataFrame
        Columns: qoi, estimate_type, n_replicates, mean, replicate_std,
        replicate_rel_std, replicate_std_ci95_low, replicate_std_ci95_high,
        internal_mc_std_rms, internal_mc_rel_err, var_ratio_replicate_to_internal,
        excess_std, std_method.  ``replicate_std`` is the estimate to use as the
        per-run statistical noise; the internal comparison is NaN where the
        internal std is only an upper bound.
    """
    import pandas as pd
    from scipy import stats

    rows = []
    for q in qois:
        if q not in df:
            continue
        values = pd.to_numeric(df[q], errors='coerce').dropna()
        n = int(len(values))
        if n == 0:
            continue
        mean = float(values.mean())
        var = float(values.var(ddof=1)) if n > 1 else float('nan')
        std = float(np.sqrt(var)) if n > 1 else float('nan')
        lo = hi = float('nan')
        if n > 1 and var > 0:
            dof = n - 1
            lo = float(np.sqrt(dof * var / stats.chi2.ppf(0.975, dof)))
            hi = float(np.sqrt(dof * var / stats.chi2.ppf(0.025, dof)))

        col = f"{q}{MC_STD_SUFFIX}"
        int_rms = ratio = excess = int_rel = float('nan')
        if col in df:
            mc = pd.to_numeric(df[col], errors='coerce').dropna()
            if len(mc):
                int_var = float((mc ** 2).mean())
                int_rms = float(np.sqrt(int_var))
                int_rel = int_rms / abs(mean) if mean else float('nan')
                if std_method(q) != STD_UPPER and int_var > 0 and n > 1:
                    ratio = var / int_var
                    excess = float(np.sqrt(max(var - int_var, 0.0)))
        rows.append({
            'qoi': q,
            'estimate_type': ESTIMATE_TYPES[vary],
            'n_replicates': n,
            'mean': mean,
            'replicate_std': std,
            'replicate_rel_std': std / abs(mean) if mean and n > 1 else float('nan'),
            'replicate_std_ci95_low': lo,
            'replicate_std_ci95_high': hi,
            'internal_mc_std_rms': int_rms,
            'internal_mc_rel_err': int_rel,
            'var_ratio_replicate_to_internal': ratio,
            'excess_std': excess,
            'std_method': std_method(q),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def make_study_dir(base_dir):
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    return tempfile.mkdtemp(prefix=f'seed_replicates_{ts}_', dir=base_dir)


def run_replicate(run_dir, cfg, python, omp_threads):
    """Write config.yaml into *run_dir*, run the model there, return its results row."""
    import pandas as pd
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as fh:
        yaml.safe_dump(cfg, fh, default_flow_style=False, sort_keys=False)
    env = dict(os.environ, OMP_NUM_THREADS=str(omp_threads))
    with open(os.path.join(run_dir, 'openmc.log'), 'w') as log:
        subprocess.run([python, MODEL_SCRIPT, '--config', 'config.yaml'],
                       cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True)
    results = cfg.get('output', {}).get('results_file', 'results.csv')
    return pd.read_csv(os.path.join(run_dir, results)).iloc[0].to_dict()


def main(argv=None):
    import pandas as pd

    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--config', '-c', default='config/model_config.yaml')
    p.add_argument('--n-replicates', '-n', type=int, default=8)
    p.add_argument('--vary', choices=sorted(ESTIMATE_TYPES), default='both')
    p.add_argument('--particles', type=int, default=None,
                   help='histories per batch (default: from config)')
    p.add_argument('--batches', type=int, default=None)
    p.add_argument('--master-seed', type=int, default=None,
                   help='default: fresh from OS entropy (recorded)')
    p.add_argument('--n-workers', type=int, default=2)
    p.add_argument('--omp-threads', type=int, default=None,
                   help='default: cores // n_workers')
    p.add_argument('--base-dir', default='.')
    args = p.parse_args(argv)

    with open(args.config) as fh:
        config = yaml.safe_load(fh)
    master_seed = args.master_seed if args.master_seed is not None else draw_master_seed()
    n_workers = max(1, args.n_workers)
    omp_threads = args.omp_threads or max(1, (os.cpu_count() or 1) // n_workers)

    study_dir = make_study_dir(args.base_dir)
    uid = os.path.basename(study_dir)
    qois = config.get('output', {}).get('qoi', [])
    base_cfg = replicate_config(config, master_seed, 0, args.vary,
                                args.particles, args.batches)
    sim = base_cfg['simulation']
    print(f"Study            : {study_dir}")
    print(f"Estimate         : {ESTIMATE_TYPES[args.vary]}")
    print(f"Replicates       : {args.n_replicates}  ({n_workers} at a time, "
          f"{omp_threads} OpenMP threads each)")
    print(f"Histories / run  : {sim['particles']} x {sim['batches']} = "
          f"{sim['particles'] * sim['batches']:.3g}")
    print(f"Master seed      : {master_seed}")

    # save_campaign_provenance only needs these attributes
    study = types.SimpleNamespace(campaign_dir=study_dir, campaign_name='seed_replicates',
                                  db_location=None)
    prov_cfg = copy.deepcopy(base_cfg)
    prov_cfg['simulation']['seed_mode'] = 'seed_replicates'
    prov_cfg['simulation'].pop('run_index', None)
    exec_params = {'exec_mode': 'local', 'n_workers': n_workers, 'omp_threads': omp_threads}
    study_info = {
        'study_type': 'seed_replicates',
        'estimate_type': ESTIMATE_TYPES[args.vary],
        'vary': args.vary,
        'n_replicates': args.n_replicates,
        'nominal_inputs': nominal_inputs(config),
    }

    def provenance(status, **extra):
        save_campaign_provenance(study, prov_cfg, args.config, status=status,
                                 exec_params=exec_params, qois=qois,
                                 extra={**study_info, **extra})

    provenance('prepared')

    python = get_openmc_python()
    runs_csv = os.path.join(study_dir, f'replicate_runs_{uid}.csv')
    rows, lock = {}, threading.Lock()

    def job(i):
        cfg = replicate_config(config, master_seed, i, args.vary,
                               args.particles, args.batches)
        row = run_replicate(os.path.join(study_dir, f'run_{i}'), cfg, python, omp_threads)
        row = {'run_index': i, **row}
        with lock:
            rows[i] = row
            pd.DataFrame([rows[k] for k in sorted(rows)]).to_csv(runs_csv, index=False)
        print(f"  run_{i} done ({len(rows)}/{args.n_replicates})", flush=True)
        return row

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(job, i) for i in range(args.n_replicates)]
            errors = [f.exception() for f in futures if f.exception()]
        if errors:
            raise RuntimeError(f"{len(errors)} replicate(s) failed; first: {errors[0]!r}")
    except BaseException as exc:
        provenance('failed', error=repr(exc), completed_runs=sorted(rows))
        raise

    df = pd.DataFrame([rows[k] for k in sorted(rows)])
    summary = compound_noise_summary(df, qois, args.vary)
    summary_csv = os.path.join(study_dir, f'compound_noise_{uid}.csv')
    summary.to_csv(summary_csv, index=False)
    provenance('completed', outputs={'replicate_runs': os.path.basename(runs_csv),
                                     'compound_noise': os.path.basename(summary_csv)},
               seeds=df[['run_index', *SEED_COLUMNS]].astype('int64').to_dict('records'))

    with pd.option_context('display.width', 200, 'display.max_columns', 20,
                           'display.float_format', '{:.4g}'.format):
        print(summary[['qoi', 'mean', 'replicate_std', 'replicate_rel_std',
                       'replicate_std_ci95_low', 'replicate_std_ci95_high',
                       'internal_mc_rel_err', 'var_ratio_replicate_to_internal']])
    print(f"\nSummary: {summary_csv}")
    return summary


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
