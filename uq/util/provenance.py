"""
provenance.py - campaign metadata written into the EasyVVUQ campaign directory.

``save_campaign_provenance`` writes ``provenance_<campaign_uid>.json`` and a
copy of the model configuration ``model_config_<campaign_uid>.yaml`` into the
campaign directory.  It is called once when the campaign is prepared
(``status: prepared``) and again at the end (``status: completed`` plus output
paths); each call overwrites the JSON, so an aborted campaign still leaves the
metadata of its start behind.

The campaign UID is the basename of the campaign directory created by
EasyVVUQ (``openmc_campaign_<timestamp>_<random>``), which is unique per
campaign; the EasyVVUQ database ``campaign_id`` is not (it is 1 in every
fresh database).

Recorded: git commit / branch / dirty state of this repository, Python and
package versions, OpenMC executable and nuclear-data library (path and
checksum of ``cross_sections.xml``), host and SLURM job, command line, UQ and
execution settings, seeding, uncertain parameters, QoIs, config checksum and
any extra fields (e.g. output paths) passed by the caller.
"""

import datetime
import getpass
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys

import yaml

_REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_PACKAGES = ('openmc', 'easyvvuq', 'chaospy', 'numpy', 'scipy', 'pandas',
             'matplotlib', 'yaml', 'qcg.pilotjob', 'easyqcgpj')

_SLURM_VARS = ('SLURM_JOB_ID', 'SLURM_JOB_NAME', 'SLURM_JOB_NODELIST',
               'SLURM_NTASKS', 'SLURM_CPUS_PER_TASK', 'SLURM_JOB_ACCOUNT',
               'SLURM_JOB_PARTITION', 'SLURM_SUBMIT_DIR')


def campaign_uid(campaign):
    """Unique campaign identifier: basename of the EasyVVUQ campaign directory."""
    return os.path.basename(os.path.normpath(campaign.campaign_dir))


def provenance_path(campaign):
    """Path of the provenance JSON for *campaign*."""
    return os.path.join(campaign.campaign_dir,
                        f"provenance_{campaign_uid(campaign)}.json")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _git(*args):
    try:
        out = subprocess.run(['git', '-C', _REPO_DIR, *args], capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_info():
    """Commit, branch, remote and uncommitted changes of this repository."""
    status = _git('status', '--porcelain')
    return {
        'repo_dir': _REPO_DIR,
        'commit': _git('rev-parse', 'HEAD'),
        'branch': _git('rev-parse', '--abbrev-ref', 'HEAD'),
        'describe': _git('describe', '--always', '--dirty', '--tags'),
        'remote': _git('remote', 'get-url', 'origin'),
        'dirty': bool(status) if status is not None else None,
        'uncommitted_files': status.splitlines() if status else [],
    }


def package_versions():
    """Versions of the Python packages relevant to the campaign (None = not installed)."""
    import importlib
    versions = {'python': sys.version.split()[0], 'python_executable': sys.executable}
    for name in _PACKAGES:
        try:
            mod = importlib.import_module(name)
            versions[name] = getattr(mod, '__version__', 'unknown')
        except Exception:  # noqa: BLE001 – any import failure means "unavailable"
            versions[name] = None
    return versions


def openmc_info(exec_params=None):
    """
    OpenMC executable and nuclear data seen by the orchestrating process.

    In ``spack`` exec mode the runs use the Spack environment instead, which
    is recorded in ``exec_params``; the values here then describe the
    orchestrator only.
    """
    exe = shutil.which('openmc')
    version = None
    if exe:
        try:
            out = subprocess.run([exe, '--version'], capture_output=True,
                                 text=True, timeout=30)
            version = (out.stdout or out.stderr).strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            version = None
    xs = os.environ.get('OPENMC_CROSS_SECTIONS')
    xs_info = {'path': xs, 'sha256': None, 'library_dir': None}
    if xs and os.path.isfile(xs):
        xs_info['sha256'] = _sha256(xs)
        xs_info['library_dir'] = os.path.dirname(os.path.abspath(xs))
    return {
        'executable': exe,
        'version': version,
        'cross_sections': xs_info,
        'exec_mode': (exec_params or {}).get('exec_mode', 'local'),
    }


def host_info():
    """Host, user, OS and SLURM job information."""
    return {
        'hostname': socket.gethostname(),
        'user': getpass.getuser(),
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'slurm': {k: os.environ[k] for k in _SLURM_VARS if k in os.environ},
    }


def _jsonable(obj):
    """Best-effort conversion for json.dump (numpy scalars, paths, objects)."""
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    return str(obj)


def save_campaign_provenance(campaign, config, config_file, *, status,
                             uq_params=None, exec_params=None,
                             param_specs=None, qois=None, extra=None):
    """
    Write all campaign metadata into the campaign directory.

    Parameters
    ----------
    campaign : easyvvuq.Campaign
        The campaign (only ``campaign_dir``, ``campaign_name``,
        ``db_location`` and the active sampler are read).
    config : dict
        Loaded model configuration (after the master seed was resolved).
    config_file : str
        Path of the YAML template used by the encoder.
    status : str
        ``'prepared'``, ``'completed'`` or ``'failed'``.
    uq_params, exec_params : dict or None
        UQ and execution settings.
    param_specs : list[dict] or None
        Uncertain-parameter specs (name, path, mean, relative_stdev, pdf).
    qois : list[str] or None
        Quantities of interest.
    extra : dict or None
        Further fields merged into the record (e.g. output file paths).

    Returns
    -------
    str
        Path of the provenance JSON.
    """
    uid = campaign_uid(campaign)
    path = provenance_path(campaign)

    # Keep the first creation time across the prepared -> completed rewrite
    created = None
    if os.path.exists(path):
        try:
            with open(path) as fh:
                created = json.load(fh).get('created')
        except (OSError, ValueError):
            created = None
    now = datetime.datetime.now().astimezone().isoformat(timespec='seconds')

    config_copy = os.path.join(campaign.campaign_dir, f"model_config_{uid}.yaml")
    with open(config_copy, 'w') as fh:
        yaml.safe_dump(config, fh, default_flow_style=False, sort_keys=False)

    sim = config.get('simulation', {})
    try:
        sampler = campaign.get_active_sampler()
        sampler_info = {'class': type(sampler).__name__,
                        'n_samples': int(sampler.n_samples)}
    except Exception:  # noqa: BLE001 – sampler details are optional
        sampler_info = None

    record = {
        'campaign_uid': uid,
        'campaign_name': campaign.campaign_name,
        'campaign_dir': os.path.abspath(campaign.campaign_dir),
        'db_location': campaign.db_location,
        'status': status,
        'created': created or now,
        'updated': now,
        'command_line': sys.argv,
        'working_dir': os.getcwd(),
        'git': git_info(),
        'software': package_versions(),
        'openmc': openmc_info(exec_params),
        'host': host_info(),
        'config': {
            'template_file': os.path.abspath(config_file),
            'template_sha256': _sha256(config_file) if os.path.isfile(config_file) else None,
            'resolved_copy': os.path.basename(config_copy),
        },
        'simulation': {
            'particles': sim.get('particles'),
            'batches': sim.get('batches'),
            'seed_mode': sim.get('seed_mode', 'fixed'),
            'master_seed': sim.get('master_seed'),
            'fixed_seed': sim.get('seed'),
        },
        'uq': uq_params or {},
        'sampler': sampler_info,
        'execution': exec_params or {},
        'uncertain_parameters': param_specs or [],
        'qois': list(qois or []),
    }
    if extra:
        record.update(extra)

    with open(path, 'w') as fh:
        json.dump(record, fh, indent=2, default=_jsonable)
    return path
