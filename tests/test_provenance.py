"""Tests for uq/util/provenance.py (campaign metadata in the campaign dir)."""

import json
import os
import sys

import pytest
import yaml

_uq_dir = os.path.join(os.path.dirname(__file__), '..', 'uq')
if _uq_dir not in sys.path:
    sys.path.insert(0, os.path.abspath(_uq_dir))

from util.provenance import (  # noqa: E402
    campaign_uid, git_info, package_versions, provenance_path,
    save_campaign_provenance)

_BASE_CONFIG = os.path.join(_uq_dir, 'config', 'model_config.yaml')


class _Sampler:
    n_samples = 32


class _FakeCampaign:
    def __init__(self, campaign_dir):
        self.campaign_dir = campaign_dir
        self.campaign_name = 'openmc_campaign_20261213_120000_'
        self.db_location = f"sqlite:///{campaign_dir}/campaign.db"

    def get_active_sampler(self):
        return _Sampler()


@pytest.fixture()
def campaign(tmp_path):
    d = tmp_path / 'openmc_campaign_20261213_120000_k3j9x2'
    d.mkdir()
    return _FakeCampaign(str(d))


@pytest.fixture()
def config():
    with open(_BASE_CONFIG) as fh:
        cfg = yaml.safe_load(fh)
    cfg['simulation']['master_seed'] = 987654321
    return cfg


def _save(campaign, config, status='prepared', **kw):
    return save_campaign_provenance(
        campaign, config, _BASE_CONFIG, status=status,
        uq_params={'uq_scheme': 'pce', 'p_order': 1},
        exec_params={'exec_mode': 'local'},
        param_specs=[{'name': 'geometry_pebble_radius', 'mean': 0.1,
                      'relative_stdev': 0.05, 'pdf': 'normal',
                      'path': 'geometry.pebble_radius'}],
        qois=['tritium_production_rate'], **kw)


class TestCampaignUid:
    def test_uid_is_dir_basename(self, campaign):
        assert campaign_uid(campaign) == 'openmc_campaign_20261213_120000_k3j9x2'
        assert provenance_path(campaign).endswith(
            'provenance_openmc_campaign_20261213_120000_k3j9x2.json')

    def test_real_easyvvuq_campaigns_have_unique_uids(self, tmp_path):
        uq = pytest.importorskip('easyvvuq')
        a = uq.Campaign(name='openmc_campaign_TS_', work_dir=str(tmp_path))
        b = uq.Campaign(name='openmc_campaign_TS_', work_dir=str(tmp_path))
        assert campaign_uid(a) != campaign_uid(b)
        assert campaign_uid(a).startswith('openmc_campaign_TS_')


class TestSaveCampaignProvenance:
    def test_files_in_campaign_dir(self, campaign, config):
        path = _save(campaign, config)
        uid = campaign_uid(campaign)
        assert os.path.dirname(path) == campaign.campaign_dir
        assert os.path.basename(path) == f'provenance_{uid}.json'
        copy = os.path.join(campaign.campaign_dir, f'model_config_{uid}.yaml')
        with open(copy) as fh:
            assert yaml.safe_load(fh)['simulation']['master_seed'] == 987654321

    def test_record_contents(self, campaign, config):
        with open(_save(campaign, config)) as fh:
            rec = json.load(fh)
        assert rec['campaign_uid'] == campaign_uid(campaign)
        assert rec['status'] == 'prepared'
        assert rec['simulation']['master_seed'] == 987654321
        assert rec['simulation']['seed_mode'] == 'per_run'
        assert rec['sampler'] == {'class': '_Sampler', 'n_samples': 32}
        assert rec['uq']['uq_scheme'] == 'pce'
        assert rec['uncertain_parameters'][0]['name'] == 'geometry_pebble_radius'
        assert rec['qois'] == ['tritium_production_rate']
        assert len(rec['config']['template_sha256']) == 64
        for key in ('git', 'software', 'openmc', 'host', 'command_line'):
            assert key in rec
        assert 'cross_sections' in rec['openmc']

    def test_completed_keeps_created_and_adds_outputs(self, campaign, config):
        path = _save(campaign, config)
        with open(path) as fh:
            created = json.load(fh)['created']
        _save(campaign, config, status='completed',
              extra={'outputs': {'run_table': 'x.csv'}})
        with open(path) as fh:
            rec = json.load(fh)
        assert rec['status'] == 'completed'
        assert rec['created'] == created
        assert rec['outputs'] == {'run_table': 'x.csv'}

    def test_numpy_values_serialise(self, campaign, config):
        import numpy as np
        path = _save(campaign, config, extra={'value': np.float64(1.5),
                                               'arr': np.arange(3)})
        with open(path) as fh:
            rec = json.load(fh)
        assert rec['value'] == 1.5 and rec['arr'] == [0, 1, 2]


def test_git_info_of_this_repo():
    info = git_info()
    if info['commit'] is None:
        pytest.skip('git not available')
    assert len(info['commit']) == 40
    assert isinstance(info['dirty'], bool)


def test_package_versions_lists_core_packages():
    v = package_versions()
    assert v['python']
    for name in ('openmc', 'easyvvuq', 'numpy'):
        assert name in v


# ── Parallel (spack / QCG-PJ) execution wiring ───────────────────────────────

class TestSpackExecution:
    """run_uq_campaign(exec_mode='spack') must use easyvvuq.actions.QCGPJPool."""

    @pytest.fixture()
    def fakes(self, monkeypatch, tmp_path):
        import types
        calls = {}

        class FakeExecutor:
            def __init__(self, *args, wd='.', resources=None, **kw):
                calls['executor'] = {'wd': wd, 'resources': resources}

        class FakePool:
            def __init__(self, qcgpj_executor=None, **kw):
                calls['pool_executor'] = qcgpj_executor

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        qcgpj_mod = types.ModuleType('qcg.pilotjob.executor_api.qcgpj_executor')
        qcgpj_mod.QCGPJExecutor = FakeExecutor
        for name in ('qcg', 'qcg.pilotjob', 'qcg.pilotjob.executor_api'):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, 'qcg.pilotjob.executor_api.qcgpj_executor', qcgpj_mod)
        import easyvvuq.actions
        monkeypatch.setattr(easyvvuq.actions, 'QCGPJPool', FakePool)

        class Campaign:
            campaign_dir = str(tmp_path)

            def execute(self, pool=None):
                calls['pool'] = pool
                return self

            def collate(self):
                calls['collated'] = True

        return calls, Campaign()

    def test_n_cores_passed_as_resources(self, fakes):
        from easyvvuq_openmc import run_uq_campaign
        calls, campaign = fakes
        run_uq_campaign(campaign, exec_params={'exec_mode': 'spack', 'n_cores': 4})
        assert calls['executor'] == {'wd': campaign.campaign_dir, 'resources': '4'}
        assert calls['pool'] is not None and calls['collated']

    def test_auto_cores(self, fakes):
        from easyvvuq_openmc import run_uq_campaign
        calls, campaign = fakes
        run_uq_campaign(campaign, exec_params={'exec_mode': 'spack'})
        assert calls['executor']['resources'] is None


# ── Local parallel execution ─────────────────────────────────────────────────

class TestLocalParallelism:
    def test_defaults_serial_with_all_cores(self, monkeypatch):
        from easyvvuq_openmc import resolve_local_parallelism
        monkeypatch.setattr(os, 'cpu_count', lambda: 22)
        p = {'exec_mode': 'local'}
        assert resolve_local_parallelism(p) == (1, 22)
        assert p['n_workers'] == 1 and p['omp_threads'] == 22

    def test_threads_split_between_workers(self, monkeypatch):
        from easyvvuq_openmc import resolve_local_parallelism
        monkeypatch.setattr(os, 'cpu_count', lambda: 22)
        assert resolve_local_parallelism({'n_workers': 4}) == (4, 5)
        assert resolve_local_parallelism({'n_workers': 64}) == (64, 1)

    def test_explicit_threads(self):
        from easyvvuq_openmc import resolve_local_parallelism
        assert resolve_local_parallelism({'n_workers': 2, 'omp_threads': 3}) == (2, 3)

    def test_run_uses_bounded_pool_and_sets_omp(self, monkeypatch, tmp_path):
        from concurrent.futures import ThreadPoolExecutor
        from easyvvuq_openmc import run_uq_campaign
        monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
        seen = {}

        class Campaign:
            campaign_dir = str(tmp_path)

            def execute(self, pool=None):
                seen['pool'] = pool
                seen['omp'] = os.environ.get('OMP_NUM_THREADS')
                return self

            def collate(self):
                seen['collated'] = True

        run_uq_campaign(Campaign(), exec_params={'exec_mode': 'local',
                                                 'n_workers': 3, 'omp_threads': 2})
        assert isinstance(seen['pool'], ThreadPoolExecutor)
        assert seen['pool']._max_workers == 3
        assert seen['omp'] == '2' and seen['collated']
