"""
easyvvuq_openmc.py – EasyVVUQ forward uncertainty propagation for OpenMC TBM.

Propagates uncertainties through an OpenMC fixed-source neutron irradiation
model of a Test Blanket Module (TBM) with Li2TiO3 ceramic pebbles.

Uncertain parameters are **auto-discovered** from the YAML configuration file.
Any parameter specified as a dictionary with ``mean``, ``relative_stdev``, and
``pdf`` keys is treated as uncertain.  Plain scalar values are fixed.

If a parameter is a plain scalar but is listed in the ``vary`` set (or if a
distribution dict is incomplete), a warning is emitted and a Uniform
distribution with CoV = 0.05 is applied by default.

Quantities of interest (QoIs) are read from ``output.qoi`` in the config.

Supports two UQ methods:
  * Polynomial Chaos Expansion (PCE) via ``uq_scheme: pce``
  * Quasi-Monte Carlo (QMC) via ``uq_scheme: qmc``

Execution modes (``--exec-mode``)
----------------------------------
local (default)
    OpenMC samples run on this machine with the Python of the ``openmc-env``
    conda environment (or the current one).  ``--n-workers N`` samples run
    concurrently (default 1 = serial), each with ``--omp-threads T`` OpenMP
    threads (default: cores // N, passed as OMP_NUM_THREADS).  No additional
    dependencies are required.

    Example commands::

        python easyvvuq_openmc.py --exec-mode local --uq-scheme pce --p-order 2
        python easyvvuq_openmc.py --n-workers 4 --uq-scheme pce --p-order 1

spack
    EasyVVUQ orchestration stays in the regular Python environment.
    Each individual OpenMC run is dispatched as an independent task via
    **QCG Pilot Job Manager** (``qcg-pilotjob``) and is wrapped with
    ``spack -e <SPACK_ENV> env run python3 ...`` so that the correct
    OpenMC build and its libraries are loaded automatically.

    Spack-related variables (all have sensible defaults, override via CLI):

    +--------------+--------------------+----------------------------------------------+
    | CLI flag     | Default            | Meaning                                      |
    +==============+====================+==============================================+
    | --spack-env  | $WORK/my_openc_env | Spack env name or path containing OpenMC     |
    +--------------+--------------------+----------------------------------------------+
    | --spack-bin  | auto-detected      | Path to the ``spack`` executable             |
    +--------------+--------------------+----------------------------------------------+
    | --n-cores    | all available      | Max concurrent OpenMC tasks                  |
    +--------------+--------------------+----------------------------------------------+

    The per-sample command issued by QCG-PJ is::

        {spack_bin} -e {spack_env} env run python3 openmc_model_run.py --config config.yaml

    Example: run 4 samples in parallel on a local workstation::

        python easyvvuq_openmc.py --exec-mode spack --n-cores 4 \
            --spack-env $WORK/my_openc_env \
            --spack-bin ~/spack/bin/spack \
            --uq-scheme pce --p-order 2

ARCHER2 (Spack via modules, 1 node / 128 cores)
-------------------------------------------------
On ARCHER2, Spack is a shared module installation; the full binary path is::

    /mnt/lustre/a2fs-nvme/work/y07/shared/apps/dev/spack/1.0.2/spack/bin/spack

The standard way to use OpenMC on ARCHER2 is::

    module load other-software
    module load spack
    spack env activate my_openmc_env
    spack load openmc

For the UQ campaign we keep the EasyVVUQ orchestrator outside the Spack env
and have QCG-PJ dispatch each sample task with ``spack ... env run python3``.
Loading the Spack module in the batch script is sufficient because the
environment variables set by ``module load spack`` (SPACK_ROOT, etc.) are
**inherited by every QCG-PJ subprocess**, so Spack can find ``my_openmc_env``
by name without the module being re-loaded inside each task.

Batch submission (see ``slurm/archer2_openmc_uq.sh`` for the full script)::

    sbatch slurm/archer2_openmc_uq.sh

Minimal ARCHER2 SLURM script template::

    #!/bin/bash
    #SBATCH --job-name=openmc_uq
    #SBATCH --nodes=1
    #SBATCH --ntasks-per-node=128
    #SBATCH --cpus-per-task=1
    #SBATCH --time=04:00:00
    #SBATCH --partition=standard
    #SBATCH --qos=standard
    #SBATCH --account=<YOUR_BUDGET_CODE>

    # Set $WORK explicitly (pattern: /work/<project>/<group>/<username>)
    export WORK=/work/<YOUR_PROJECT>/<YOUR_GROUP>/<YOUR_USERNAME>

    # Load Spack module so that named environments can be resolved.
    # $SPACK_ROOT and related vars are inherited by QCG-PJ subprocesses.
    module load other-software
    module load spack

    # Activate the EasyVVUQ orchestration virtualenv (NOT the OpenMC Spack env)
    source "$WORK/easyvvuq-env/bin/activate"

    SPACK_BIN="/mnt/lustre/a2fs-nvme/work/y07/shared/apps/dev/spack/1.0.2/spack/bin/spack"

    python "$WORK/OpenMC_NIUQ/uq/easyvvuq_openmc.py" \
        --exec-mode spack \
        --spack-bin  "$SPACK_BIN" \
        --spack-env  my_openmc_env \
        --uq-scheme  pce \
        --p-order    2

What SLURM / QCG-PJ sees on ARCHER2
--------------------------------------
* ``$SLURM_NTASKS=128``, ``$SLURM_JOB_NODELIST=<node>`` are read automatically
  by QCG-PJ's ``LocalManager``; no ``--n-cores`` flag is needed.
* For each UQ sample QCG-PJ spawns one worker process running::

      /mnt/lustre/.../spack -e my_openmc_env env run \
          python3 openmc_model_run.py --config config.yaml

* ``spack -e my_openmc_env env run`` sets PATH and LD_LIBRARY_PATH for that
  worker so it finds the correct OpenMC shared libraries, then execs python3.
* Up to 128 workers run concurrently, one per physical core.
* The EasyVVUQ orchestrator itself is single-threaded and occupies one core;
  effective OpenMC concurrency is therefore 127-128 depending on OS scheduling.

Usage summary
--------------
    # Run with the default config located in uq/config/model_config.yaml
    python easyvvuq_openmc.py

    # Run with a custom config
    python easyvvuq_openmc.py --config path/to/config.yaml

    # Select UQ scheme and polynomial order explicitly
    python easyvvuq_openmc.py --uq-scheme pce --p-order 2
    python easyvvuq_openmc.py --uq-scheme qmc --n-samples 256

Adding new uncertain parameters
---------------------------------
To add a new uncertain parameter to the UQ campaign you only need to modify
the YAML configuration file (``model_config.yaml``):

1. Express the parameter as a dictionary with ``mean``, ``relative_stdev``,
   and ``pdf`` keys instead of a plain scalar value.
2. In ``openmc_model_run.py``, read the parameter value through the
   ``_get_mean()`` helper so that both scalar and distribution-dict formats
   are handled transparently.

The functions ``discover_uncertain_parameters()``,
``define_parameter_distributions()``, and ``prepare_uq_campaign()`` in this
module will automatically pick up the new parameter from the config -- **no
code changes are needed in this file**.
"""

import argparse
import logging
import os
from concurrent.futures import ThreadPoolExecutor
import pickle
import sys
import warnings
from datetime import datetime

import chaospy as cp
import easyvvuq as uq
import numpy as np
from easyvvuq.actions import (
    Actions,
    CreateRunDirectory,
    Decode,
    Encode,
    ExecuteLocal,
)

# ── Path setup ────────────────────────────────────────────────────────────────
_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

parent_dir = os.path.dirname(_here)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# ── Local imports ─────────────────────────────────────────────────────────────
from util.Encoder import AdvancedYAMLEncoder
from util.provenance import campaign_uid, save_campaign_provenance
from util.mc_error import NOISE_WARNING_FRACTION, mc_std_columns, noise_summary
from util.pce_noise import pce_noise_tables
from util.seeding import SEED_COLUMNS, draw_master_seed
from util.utils import (
    add_timestamp_to_filename,
    load_config,
    validate_execution_setup,
)
from visualisation import visualise_results

# ── Logging setup ─────────────────────────────────────────────────────────────
logger = logging.getLogger("openmc_uq")

_DEFAULT_COV = 0.05
_DEFAULT_PDF = "uniform"


def setup_logging(log_file=None):
    """
    Configure logging to write to both the console and a file.

    Parameters
    ----------
    log_file : str or None
        Path to the log file.  When *None* a timestamped name is generated.

    Returns
    -------
    str
        Path to the log file.
    """
    if log_file is None:
        log_file = add_timestamp_to_filename("openmc_uq_campaign.log")

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Remove pre-existing handlers to avoid duplicate output on repeated calls
    for h in root.handlers[:]:
        root.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler (INFO and above)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # File handler (DEBUG and above – captures everything)
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    logger.info("Logging initialised.  Log file: %s", log_file)
    return log_file


# ---------------------------------------------------------------------------
# Auto-discovery of uncertain parameters from config
# ---------------------------------------------------------------------------

def _walk_config(node, prefix=""):
    """
    Recursively yield ``(dot_path, value)`` for every leaf in *node*.

    A leaf is either a scalar or a dict that contains the special key
    ``mean`` (i.e. a UQ-spec node).
    """
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and "mean" in value:
            # This is an uncertain-parameter spec node
            yield path, value
        elif isinstance(value, dict):
            yield from _walk_config(value, prefix=path)


def discover_uncertain_parameters(config):
    """
    Scan the config dict and return information about every uncertain
    parameter (those specified with ``mean`` / ``relative_stdev`` / ``pdf``).

    Returns
    -------
    list[dict]
        Each element has keys ``name``, ``path``, ``mean``, ``relative_stdev``,
        ``pdf``.  ``name`` is the leaf key (e.g. ``'density'`` becomes
        ``'li_ceramic_density'`` only after the caller applies a naming
        convention).
    """
    # Sections we scan for uncertain parameters
    found = []
    for dot_path, spec in _walk_config(config):
        mean = float(spec.get("mean", 0.0))
        rel_std = float(spec.get("relative_stdev", _DEFAULT_COV))
        pdf = spec.get("pdf", None)

        if pdf is None:
            warnings.warn(
                f"Parameter at '{dot_path}' has a 'mean' key but no 'pdf'. "
                f"Applying default Uniform distribution with CoV={_DEFAULT_COV}.",
                stacklevel=2,
            )
            pdf = _DEFAULT_PDF

        # Derive a short parameter name from the YAML path.
        # Convention: join the last two path components with '_'
        # e.g. "materials.li_ceramic.density" -> "li_ceramic_density"
        parts = dot_path.split(".")
        if len(parts) >= 2:
            short_name = f"{parts[-2]}_{parts[-1]}"
        else:
            short_name = parts[-1]

        found.append({
            "name": short_name,
            "path": dot_path,
            "mean": mean,
            "relative_stdev": rel_std,
            "pdf": pdf,
        })

    logger.info("Auto-discovered %d uncertain parameter(s) from config.", len(found))
    for p in found:
        logger.info("  • %s  (path=%s, mean=%.4g, CoV=%.3g, pdf=%s)",
                     p["name"], p["path"], p["mean"], p["relative_stdev"], p["pdf"])
    return found


# ---------------------------------------------------------------------------
# Parameter & distribution definitions
# ---------------------------------------------------------------------------

def define_model_parameters(config):
    """
    Return the EasyVVUQ parameter dictionary and the list of QoI column names,
    both derived entirely from the YAML configuration file.

    Parameters that are specified with ``mean`` / ``relative_stdev`` / ``pdf``
    in the config are treated as uncertain; all others are fixed.
    """
    uncertain = discover_uncertain_parameters(config)

    parameters = {}
    for p in uncertain:
        parameters[p["name"]] = {"type": "float", "default": p["mean"]}

    # QoI column names – read from config (fall back to original two)
    qois = config.get("output", {}).get("qoi", [
        "tritium_production_rate",
        "total_neutron_flux",
    ])

    return parameters, qois, uncertain


def define_parameter_distributions(config, uncertain_specs=None,
                                   cov_override=None, dist_override=None):
    """
    Build a chaospy distribution for each uncertain parameter.

    Parameters
    ----------
    config : dict
        Loaded YAML configuration.
    uncertain_specs : list[dict] or None
        Output of ``discover_uncertain_parameters()``.  When *None* the
        discovery is run internally.
    cov_override : float or None
        If given, apply this coefficient of variation (CoV) to all params.
    dist_override : str or None
        If given, use this distribution family for all params.

    Returns
    -------
    dict
        Mapping from parameter name to chaospy distribution.
    """
    if uncertain_specs is None:
        uncertain_specs = discover_uncertain_parameters(config)

    _dist_map = {
        "normal":    cp.Normal,
        "uniform":   cp.Uniform,
        "lognormal": cp.LogNormal,
    }
    _expansion = {"normal": 1.0, "uniform": np.sqrt(3)}

    distributions = {}
    for spec in uncertain_specs:
        name = spec["name"]
        mean = spec["mean"]
        rel_std = float(cov_override if cov_override is not None
                        else spec["relative_stdev"])
        dist_name = (dist_override if dist_override is not None
                     else spec["pdf"])

        if dist_name not in _dist_map:
            raise ValueError(
                f"Unsupported distribution '{dist_name}' for parameter '{name}'. "
                f"Supported: {list(_dist_map)}"
            )

        k = _expansion.get(dist_name, 1.0)
        if dist_name == 'uniform':
            lo = mean * (1.0 - k * rel_std)
            hi = mean * (1.0 + k * rel_std)
            distributions[name] = cp.Uniform(lo, hi)
        elif dist_name == 'normal':
            distributions[name] = cp.Normal(mean, mean * rel_std)
        elif dist_name == 'lognormal':
            distributions[name] = cp.LogNormal(np.log(mean), rel_std)

    logger.info("Parameter distributions: %s", distributions)
    return distributions


# ---------------------------------------------------------------------------
# Campaign preparation
# ---------------------------------------------------------------------------

def prepare_uq_campaign(config, config_file, fixed_params=None, uq_params=None,
                        exec_params=None):
    """
    Build and return a fully configured EasyVVUQ campaign.

    The uncertain parameters, their encoder paths, and QoIs are all
    derived from the YAML config – no hard-coded parameter lists.

    Parameters
    ----------
    config : dict
        Loaded YAML configuration.
    config_file : str
        Path to the YAML configuration file (used as encoder template).
    fixed_params : dict or None
        Parameters fixed for every run (not sampled by EasyVVUQ).
    uq_params : dict or None
        UQ method settings (``uq_scheme``, ``p_order``, ``n_samples``).
    exec_params : dict or None
        Execution settings forwarded to :func:`~util.utils.validate_execution_setup`.
        When *None*, defaults to ``{'exec_mode': 'local'}``.
        See module docstring for all supported keys.

    Returns
    -------
    tuple : (campaign, qois, distributions, timestamp, sampler)
    """
    parameters, qois, uncertain_specs = define_model_parameters(config)

    # ── Build encoder mappings automatically ──────────────────────────────────
    # Each uncertain spec carries its YAML dot-path ending in the leaf key.
    # The encoder needs the path to the ``mean`` sub-key inside that dict.
    parameter_map = {}
    type_conversions = {}
    for spec in uncertain_specs:
        parameter_map[spec["name"]] = f"{spec['path']}.mean"
        type_conversions[spec["name"]] = float

    # ── Per-run seeding ───────────────────────────────────────────────────────
    master_seed = resolve_master_seed(config)
    if master_seed is None:
        logger.info("Seeding: fixed – every run uses simulation.seed=%s",
                    config.get('simulation', {}).get('seed', 1))
    else:
        logger.info("Seeding: per run, master_seed=%d (OpenMC and pebble-"
                    "packing seeds derived from master_seed and run index)",
                    master_seed)

    # ── Encoder ───────────────────────────────────────────────────────────────
    encoder = AdvancedYAMLEncoder(
        template_fname=config_file,
        target_filename="config.yaml",
        parameter_map=parameter_map,
        type_conversions=type_conversions,
        fixed_parameters=fixed_params or {},
        master_seed=master_seed,
    )
    logger.info("Encoder prepared with parameter map: %s", parameter_map)

    # ── Decoder ───────────────────────────────────────────────────────────────
    results_file = config.get('output', {}).get('results_file', 'results.csv')
    # Seeds and per-run MC errors are decoded too, so they are stored with
    # each run in the campaign DB and the run table; the analysis only uses
    # ``qois``.
    decoder = uq.decoders.SimpleCSV(
        target_filename=results_file,
        output_columns=list(qois) + mc_std_columns(qois) + list(SEED_COLUMNS),
    )
    logger.info("Decoder prepared for QoIs: %s", qois)

    # ── Execution command ─────────────────────────────────────────────────────
    exec_cmd, _script_path = validate_execution_setup(exec_params)
    execute = ExecuteLocal(exec_cmd)
    logger.info("Execution command: %s", exec_cmd)

    # ── Actions ───────────────────────────────────────────────────────────────
    actions = Actions(
        CreateRunDirectory('run_dir'),
        Encode(encoder),
        execute,
        Decode(decoder),
    )

    # ── Campaign ──────────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    campaign = uq.Campaign(
        name=f"openmc_campaign_{timestamp}_",
        params=parameters,
        actions=actions,
    )

    # ── Distributions & sampler ───────────────────────────────────────────────
    distributions = define_parameter_distributions(
        config, uncertain_specs=uncertain_specs)

    uq_params = uq_params or {}
    scheme = uq_params.get('uq_scheme', 'pce')

    if scheme == 'pce':
        p_order = uq_params.get('p_order', 1)
        logger.info("Using PCE sampler with polynomial order %d", p_order)
        sampler = uq.sampling.PCESampler(vary=distributions, polynomial_order=p_order)

    elif scheme == 'qmc':
        n_samples = uq_params.get('n_samples', 128)
        logger.info("Using QMC sampler with %d samples", n_samples)
        sampler = uq.sampling.QMCSampler(vary=distributions, n_mc_samples=n_samples)

    else:
        raise ValueError(
            f"Unsupported UQ scheme '{scheme}'. Choose 'pce' or 'qmc'."
        )

    campaign.set_sampler(sampler)
    logger.info("Campaign prepared. Sampler: %s", sampler)

    return campaign, qois, distributions, timestamp, sampler


# ---------------------------------------------------------------------------
# Seeding and run table
# ---------------------------------------------------------------------------

def resolve_master_seed(config):
    """
    Return the campaign master seed, or None for fixed seeding.

    ``simulation.seed_mode: per_run`` (default when absent: ``fixed``) enables
    per-run seeds.  ``simulation.master_seed: null`` draws a fresh one.  The
    resolved value is written back into *config* so it is persisted with the
    campaign config pickle.
    """
    sim = config.setdefault('simulation', {})
    if sim.get('seed_mode', 'fixed') != 'per_run':
        return None
    if sim.get('master_seed') is None:
        sim['master_seed'] = draw_master_seed()
    sim['master_seed'] = int(sim['master_seed'])
    return sim['master_seed']


def _flatten_column(col):
    """EasyVVUQ collation columns are tuples like ('qoi', 0) -> 'qoi'."""
    if not isinstance(col, tuple):
        return col
    parts = [str(x) for x in col if x not in ('', 0)]
    return '_'.join(parts) if parts else str(col[0])


def save_mc_noise_summary(run_table, campaign, qois):
    """
    Write ``<campaign_dir>/mc_noise_summary_<campaign_uid>.csv`` from the
    per-run table and log QoIs whose run-to-run spread is mostly Monte Carlo
    noise.  Returns the file path, or None when the run table is missing.
    """
    import pandas as pd
    if not run_table or not os.path.exists(run_table):
        return None
    summary = noise_summary(pd.read_csv(run_table), qois)
    path = os.path.join(campaign.campaign_dir,
                        f"mc_noise_summary_{campaign_uid(campaign)}.csv")
    summary.to_csv(path, index=False)
    logger.info("Per-run Monte Carlo error vs ensemble spread:")
    for row in summary.itertuples():
        if row.noise_variance_fraction != row.noise_variance_fraction:  # NaN
            share = "  n/a (MC std is an upper bound)"
        else:
            share = f"{row.noise_variance_fraction:5.2f}"
            if row.noise_variance_fraction > NOISE_WARNING_FRACTION:
                share += "  <-- noise-dominated"
        logger.info("  %-28s median MC rel. err %7.2f%%, MC share of variance %s",
                    row.qoi, 100 * row.median_mc_rel_err, share)
    noisy = summary.loc[summary.noise_variance_fraction > NOISE_WARNING_FRACTION, 'qoi']
    if len(noisy):
        logger.warning("Sobol indices are unreliable for noise-dominated QoIs %s; "
                       "increase simulation.particles / batches.", list(noisy))
    logger.info("MC noise summary saved to: %s", path)
    return path


def save_pce_noise_decomposition(run_table, campaign, sampler, qois):
    """
    For quadrature PCE: write ``pce_noise_<uid>.csv`` (parametric vs MC
    variance per QoI, PCE variance corrected for the noise in the
    coefficients) and ``sobol_noise_corrected_<uid>.csv``.  Returns the two
    paths, or None when not applicable (other samplers, no run table).
    """
    if not run_table or not os.path.exists(run_table):
        return None
    try:
        summary, sobol = pce_noise_tables(sampler, run_table, qois)
    except (ValueError, AttributeError, KeyError) as exc:
        logger.info("No PCE noise decomposition: %s", exc)
        return None
    uid = campaign_uid(campaign)
    p1 = os.path.join(campaign.campaign_dir, f"pce_noise_{uid}.csv")
    p2 = os.path.join(campaign.campaign_dir, f"sobol_noise_corrected_{uid}.csv")
    summary.to_csv(p1, index=False)
    sobol.to_csv(p2, index=False)
    logger.info("Parametric vs Monte Carlo uncertainty (PCE, noise bias removed):")
    for r in summary.itertuples():
        logger.info("  %-28s param %7.3f%%  MC/run %7.3f%%  eta %5.2f  noise share of PCE var %5.2f",
                    r.qoi, 100 * r.param_rel_std, 100 * r.mc_rel_std_per_run,
                    r.mc_share_single_run_eta, r.noise_share_of_pce_var)
    logger.info("PCE noise decomposition saved to: %s, %s", p1, p2)
    return p1, p2


def save_run_table(campaign):
    """
    Save one row per run (run id, sampled inputs, seeds, QoIs) as
    ``<campaign_dir>/campaign_runs_<campaign_uid>.csv``.

    Returns the file path, or None when the collation result is unavailable.
    """
    try:
        df = campaign.get_collation_result()
    except Exception as exc:  # noqa: BLE001 – persistence must not abort the campaign
        logger.warning("Could not get collation result for run table: %s", exc)
        return None
    df = df.copy()
    df.columns = [_flatten_column(c) for c in df.columns]
    path = os.path.join(campaign.campaign_dir,
                        f"campaign_runs_{campaign_uid(campaign)}.csv")
    df.to_csv(path, index=False)
    logger.info("Per-run table (inputs, seeds, QoIs) saved to: %s", path)
    return path


# ---------------------------------------------------------------------------
# Campaign execution
# ---------------------------------------------------------------------------

def resolve_local_parallelism(exec_params):
    """
    Return ``(n_workers, omp_threads)`` for local execution and store both
    in *exec_params* (so they are recorded in the provenance).

    ``n_workers`` (default 1) OpenMC runs execute concurrently, each with
    ``omp_threads`` OpenMP threads (default: available cores // n_workers,
    at least 1), so the machine is not oversubscribed.
    """
    n_workers = max(1, int(exec_params.get('n_workers') or 1))
    omp_threads = exec_params.get('omp_threads')
    if not omp_threads:
        omp_threads = max(1, (os.cpu_count() or 1) // n_workers)
    omp_threads = max(1, int(omp_threads))
    exec_params['n_workers'] = n_workers
    exec_params['omp_threads'] = omp_threads
    return n_workers, omp_threads


def run_uq_campaign(campaign, exec_params=None):
    """
    Execute all runs in the campaign and collate results.

    Parameters
    ----------
    campaign : easyvvuq.Campaign
        Fully configured EasyVVUQ campaign.
    exec_params : dict or None
        Execution settings.  The key ``exec_mode`` controls parallelism:

        * ``'local'`` (default) – serial execution in the current process.
        * ``'spack'`` – parallel execution via QCG Pilot Job Manager.
          Tasks run inside the Spack environment (see :func:`prepare_uq_campaign`).
          ``n_cores`` (int, optional) limits the number of concurrent tasks;
          when omitted QCG-PJ uses all available cores (or all allocated SLURM
          resources when running inside a SLURM allocation).

    Returns
    -------
    easyvvuq.Campaign
    """
    exec_params = exec_params or {}
    mode = exec_params.get('exec_mode', 'local')

    if mode == 'local':
        n_workers, omp_threads = resolve_local_parallelism(exec_params)
        # Each sample is an OpenMC subprocess that inherits OMP_NUM_THREADS.
        os.environ['OMP_NUM_THREADS'] = str(omp_threads)
        logger.info("Running UQ campaign locally: %d concurrent OpenMC run(s) "
                    "x %d OpenMP thread(s) each", n_workers, omp_threads)
        # An explicit pool: EasyVVUQ's default ThreadPoolExecutor() would run
        # up to min(32, cores + 4) OpenMC processes at once.
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            campaign.execute(pool=pool).collate()

    elif mode == 'spack':
        n_cores = exec_params.get('n_cores', None)
        logger.info(
            "Running UQ campaign via QCG-PJ (spack mode, n_cores=%s)…",
            n_cores if n_cores is not None else "auto",
        )
        try:
            from easyvvuq.actions import QCGPJPool  # noqa: PLC0415
            from qcg.pilotjob.executor_api.qcgpj_executor import (  # noqa: PLC0415
                QCGPJExecutor,
            )
        except ImportError as exc:
            raise ImportError(
                "exec_mode='spack' requires 'qcg-pilotjob' (QCGPJPool ships "
                "with EasyVVUQ). Install it with: pip install qcg-pilotjob"
            ) from exc

        # resources=None -> QCG-PJ uses all local cores, or the SLURM
        # allocation when running inside one; otherwise '--nodes <n_cores>'.
        executor = QCGPJExecutor(
            wd=campaign.campaign_dir,
            resources=str(n_cores) if n_cores is not None else None,
        )
        with QCGPJPool(qcgpj_executor=executor) as pool:
            campaign.execute(pool=pool).collate()

    else:
        raise ValueError(
            f"Unknown exec_mode '{mode}'. Choose: 'local' or 'spack'."
        )

    logger.info("Execution and collation complete.")
    return campaign


# ---------------------------------------------------------------------------
# Results analysis
# ---------------------------------------------------------------------------

def analyse_uq_results(campaign, qois, sampler, distributions,
                       uq_params=None):
    """
    Apply the appropriate EasyVVUQ analysis, print final UQ & SA results
    to the console / log, and return the results object.
    """
    uq_params = uq_params or {}
    scheme = uq_params.get('uq_scheme', 'pce')

    if scheme == 'pce':
        analysis = uq.analysis.PCEAnalysis(sampler=sampler, qoi_cols=qois)
    elif scheme == 'qmc':
        analysis = uq.analysis.QMCAnalysis(sampler=sampler, qoi_cols=qois)
    else:
        raise ValueError(f"Unsupported UQ scheme '{scheme}'.")

    campaign.apply_analysis(analysis)
    results = campaign.get_last_analysis()

    # ── Print final UQ & SA results ──────────────────────────────────────────
    param_names = list(distributions.keys())

    logger.info("")
    logger.info("=" * 70)
    logger.info("  FINAL UQ & SA RESULTS")
    logger.info("=" * 70)

    for qoi in qois:
        logger.info("")
        logger.info("─── QoI: %s ───", qoi)
        desc = results.describe(qoi)
        logger.info("  Descriptive statistics:\n%s", desc)

        # First-order Sobol indices
        try:
            s1 = results.sobols_first(qoi)
            logger.info("  First-order Sobol indices:")
            for p in param_names:
                val = float(np.squeeze(s1.get(p, [0.0])))
                logger.info("    %-25s  S1 = %.4f", p, val)
        except Exception:
            logger.info("  First-order Sobol indices: not available")

        # Total Sobol indices (PCE only)
        try:
            st = results.sobols_total(qoi)
            logger.info("  Total Sobol indices:")
            for p in param_names:
                val = float(np.squeeze(st.get(p, [0.0])))
                logger.info("    %-25s  ST = %.4f", p, val)
        except (AttributeError, RuntimeError):
            logger.info("  Total Sobol indices: not available (QMC scheme)")

    logger.info("")
    logger.info("=" * 70)

    # Persist to disk
    results_file = add_timestamp_to_filename("analysis_results_openmc_uq.pickle")
    with open(results_file, 'wb') as fh:
        pickle.dump(results, fh)
    logger.info("Analysis results saved to: %s", results_file)

    return results


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def perform_uq_openmc(config_file=None, fixed_params=None, uq_params=None,
                      exec_params=None):
    """
    Orchestrate the full EasyVVUQ uncertainty-propagation workflow for OpenMC.

    Parameters
    ----------
    config_file : str or None
        Path to the YAML configuration file.  When *None* the value is taken
        from the ``--config`` command-line argument (default: ``config.yaml``).
    fixed_params : dict or None
        Parameters fixed for every run (not sampled by EasyVVUQ).
    uq_params : dict or None
        UQ method settings, e.g.
        ``{'uq_scheme': 'pce', 'p_order': 2}`` or
        ``{'uq_scheme': 'qmc', 'n_samples': 256}``.
    exec_params : dict or None
        Execution settings forwarded to :func:`prepare_uq_campaign` and
        :func:`run_uq_campaign`.  When *None*, defaults to ``{'exec_mode': 'local'}``.
        Supported keys:

        exec_mode : {'local', 'spack'}
            How to run each OpenMC sample (see module docstring).
        spack_env : str
            Path to the Spack environment directory (default: ``$WORK/my_openc_env``).
        spack_bin : str
            Path to the ``spack`` executable (default: ``~/spack/bin/spack``).
        n_cores : int or None
            Maximum number of concurrent OpenMC tasks when exec_mode='spack'
            (default: all available / all allocated SLURM cores).
    """
    # ── Set up logging early ──────────────────────────────────────────────
    log_file = setup_logging()

    logger.info("")
    logger.info("! Starting OpenMC UQ campaign !")
    logger.info("time: %s", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

    # ── Resolve configuration file ────────────────────────────────────────────
    if config_file is None:
        parser = argparse.ArgumentParser(
            description='Run EasyVVUQ forward UQ campaign for OpenMC'
        )
        parser.add_argument(
            '--config', '-c',
            default=os.path.join(_here, 'config', 'model_config.yaml'),
            help='Path to YAML configuration file',
        )
        parser.add_argument(
            '--uq-scheme',
            default='pce',
            choices=['pce', 'qmc'],
            help="UQ sampling scheme: 'pce' (default) or 'qmc'",
        )
        parser.add_argument(
            '--p-order',
            type=int,
            default=1,
            help='Polynomial order for PCE (default: 1)',
        )
        parser.add_argument(
            '--n-samples',
            type=int,
            default=128,
            help='Number of samples for QMC (default: 128)',
        )
        # ── Execution-mode arguments ─────────────────────────────────────────────
        parser.add_argument(
            '--exec-mode',
            default='local',
            choices=['local', 'spack'],
            help=(
                "How to run each OpenMC sample. "
                "'local': serial, current Python env (default). "
                "'spack': parallel via QCG-PJ, each task wrapped with "
                "'spack -e <env> env run python3 ...'. "
                "Requires qcg-pilotjob to be installed."
            ),
        )
        parser.add_argument(
            '--spack-env',
            default=None,
            help=(
                "Spack environment containing OpenMC – either a named "
                "environment (e.g. my_openmc_env, resolved via spack config) "
                "or a full filesystem path. "
                "Used when --exec-mode=spack. "
                "Default: $WORK/my_openc_env. "
                "ARCHER2 example: my_openmc_env"
            ),
        )
        parser.add_argument(
            '--spack-bin',
            default=None,
            help=(
                "Path to the spack executable. "
                "Used when --exec-mode=spack. "
                "Auto-detected from known locations (including the ARCHER2 "
                "shared installation). Falls back to 'spack' on PATH. "
                "ARCHER2 default: "
                "/mnt/lustre/a2fs-nvme/work/y07/shared/apps/dev/spack/1.0.2/spack/bin/spack"
            ),
        )
        parser.add_argument(
            '--n-cores',
            type=int,
            default=None,
            help=(
                "Maximum number of concurrent OpenMC tasks when "
                "--exec-mode=spack. "
                "Default: all available cores (or all SLURM-allocated cores "
                "when running inside a SLURM allocation)."
            ),
        )
        parser.add_argument(
            '--n-workers',
            type=int,
            default=1,
            help=(
                "Number of OpenMC samples run concurrently with "
                "--exec-mode=local (default: 1, i.e. serial)."
            ),
        )
        parser.add_argument(
            '--omp-threads',
            type=int,
            default=None,
            help=(
                "OpenMP threads per OpenMC run with --exec-mode=local "
                "(default: available cores // n-workers)."
            ),
        )
        args = parser.parse_args()
        config_file = args.config

        if uq_params is None:
            uq_params = {
                'uq_scheme': args.uq_scheme,
                'p_order': args.p_order,
                'n_samples': args.n_samples,
            }

        if exec_params is None:
            exec_params = {'exec_mode': args.exec_mode}
            if args.spack_env is not None:
                exec_params['spack_env'] = args.spack_env
            if args.spack_bin is not None:
                exec_params['spack_bin'] = args.spack_bin
            if args.n_cores is not None:
                exec_params['n_cores'] = args.n_cores
            exec_params['n_workers'] = args.n_workers
            if args.omp_threads is not None:
                exec_params['omp_threads'] = args.omp_threads

    config = load_config(config_file)
    if config is None:
        logger.error("No valid configuration found – aborting.")
        return

    if uq_params is None:
        uq_params = {'uq_scheme': 'pce', 'p_order': 1}

    if exec_params is None:
        exec_params = {'exec_mode': 'local'}

    logger.info("UQ parameters: %s", uq_params)
    logger.info("Fixed parameters: %s", fixed_params)
    logger.info("Execution parameters: %s", exec_params)

    # ── Prepare ────────────────────────────────────────────────────────────────────────────
    campaign, qois, distributions, timestamp, sampler = prepare_uq_campaign(
        config, config_file,
        fixed_params=fixed_params,
        uq_params=uq_params,
        exec_params=exec_params,
    )
    _, _, uncertain_specs = define_model_parameters(config)
    uid = campaign_uid(campaign)

    def _provenance(status, extra=None):
        path = save_campaign_provenance(
            campaign, config, config_file, status=status,
            uq_params=uq_params, exec_params=exec_params,
            param_specs=uncertain_specs, qois=qois, extra=extra)
        logger.info("Campaign provenance (%s) saved to: %s", status, path)
        return path

    if exec_params.get('exec_mode', 'local') == 'local':
        resolve_local_parallelism(exec_params)
    _provenance('prepared', extra={'log_file': os.path.abspath(log_file)})

    try:
        # ── Execute ──────────────────────────────────────────────────────────
        campaign = run_uq_campaign(campaign, exec_params=exec_params)
        campaign.campaign_db.dump()
        run_table = save_run_table(campaign)
        noise_file = save_mc_noise_summary(run_table, campaign, qois)
        pce_noise_files = save_pce_noise_decomposition(run_table, campaign, sampler, qois)

        # ── Analyse ──────────────────────────────────────────────────────────
        results = analyse_uq_results(
            campaign, qois, sampler, distributions, uq_params=uq_params)

        # ── Visualise ────────────────────────────────────────────────────────
        plot_dir = os.path.abspath(f"plots_openmc_uq_{timestamp}")
        visualise_results(results, qois, distributions, output_dir=plot_dir,
                          timestamp=timestamp, param_specs=uncertain_specs,
                          config=config, noise_tables=pce_noise_files)
    except Exception as exc:
        _provenance('failed', extra={'log_file': os.path.abspath(log_file),
                                     'error': f"{type(exc).__name__}: {exc}"})
        raise

    # Persist analysis results and campaign config next to the provenance
    outputs = {}
    for label, obj in (('analysis_results', results), ('campaign_config', config)):
        path = os.path.join(campaign.campaign_dir, f"{label}_{uid}.pickle")
        with open(path, 'wb') as fh:
            pickle.dump(obj, fh)
        outputs[label] = path
    cfg_file = add_timestamp_to_filename("uq_campaign_config.pickle")
    with open(cfg_file, 'wb') as fh:
        pickle.dump(config, fh)
    logger.info("Campaign configuration saved to: %s and %s",
                cfg_file, outputs['campaign_config'])

    outputs.update({
        'run_table': run_table,
        'mc_noise_summary': noise_file,
        'plots_dir': plot_dir,
        'log_file': os.path.abspath(log_file),
        'campaign_config_cwd': os.path.abspath(cfg_file),
    })
    _provenance('completed', extra={'outputs': outputs})

    logger.info("")
    logger.info("OpenMC UQ campaign %s completed successfully!", uid)
    logger.info("Full log saved to: %s", log_file)
    return results

if __name__ == "__main__":
    perform_uq_openmc()
