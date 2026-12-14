"""Tests for per-run Monte Carlo errors (util/mc_error.py, tbm_tallies.tbm_qois_with_std)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

_uq_dir = os.path.join(os.path.dirname(__file__), '..', 'uq')
if _uq_dir not in sys.path:
    sys.path.insert(0, os.path.abspath(_uq_dir))

from tbm_tallies import TBM_QOIS, quadrature, tbm_qois_with_std  # noqa: E402
from tests.test_tbm_tallies import _statepoint  # noqa: E402
from util.mc_error import MC_STD_SUFFIX, mc_std_columns, noise_summary  # noqa: E402


def test_column_names():
    assert mc_std_columns(['a', 'tbm_heating']) == ['a_mc_std', 'tbm_heating_mc_std']
    assert MC_STD_SUFFIX == '_mc_std'


def test_quadrature():
    assert quadrature(3.0, 4.0) == pytest.approx(5.0)
    assert quadrature(np.array([3.0, 4.0]), 12.0) == pytest.approx(13.0)


class TestTbmStd:
    def _sp(self):
        incident = [+3e-3, -1e-3, 0, 0, 0, 0]
        leakage = [-2e-3, +2e-3, 0, 0, 0, 0]
        rx = [[6e-4, 6e-5, 1e-5, 0.0], [4e-4, 4e-5, 0.0, 0.0]]
        return _statepoint(incident, leakage, rx, [1e-9, 2e-9])

    def test_values_unchanged(self):
        values, stds = tbm_qois_with_std(self._sp())
        assert set(values) == set(stds) == set(TBM_QOIS)
        assert values['tbm_incident_flux'] == pytest.approx(4e-3)

    def test_std_propagation(self):
        _, s = tbm_qois_with_std(self._sp())          # stub std = 10% per bin
        s_in = np.hypot(3e-4, 1e-4)
        s_out = np.hypot(2e-4, 2e-4)
        s_abs = np.hypot(6e-5, 4e-5)
        s_mult = np.sqrt(6e-6**2 + 4e-6**2 + (2 * 1e-6)**2)
        assert s['tbm_incident_flux'] == pytest.approx(s_in)
        assert s['tbm_neutron_leakage'] == pytest.approx(s_out)
        assert s['tbm_absorption'] == pytest.approx(s_abs)
        assert s['tbm_neutron_multiplication'] == pytest.approx(s_mult)
        assert s['tbm_net_inflow'] == pytest.approx(np.hypot(s_in, s_out))
        assert s['tbm_balance_residual'] == pytest.approx(
            np.sqrt(s_in**2 + s_out**2 + s_abs**2 + s_mult**2))
        assert s['tbm_neutron_residence_time'] == pytest.approx(np.hypot(1e-10, 2e-10))

    def test_all_positive(self):
        _, s = tbm_qois_with_std(self._sp())
        assert all(v > 0 for v in s.values())


class TestNoiseSummary:
    def test_pure_noise_vs_signal(self):
        rng = np.random.default_rng(0)
        n = 2000
        # 'noisy': spread = MC noise only; 'signal': large input-driven spread
        noisy = 1.0 + rng.normal(0, 0.05, n)
        signal = rng.normal(10.0, 1.0, n) + rng.normal(0, 0.05, n)
        df = pd.DataFrame({'noisy': noisy, 'noisy_mc_std': 0.05,
                           'signal': signal, 'signal_mc_std': 0.05})
        s = noise_summary(df, ['noisy', 'signal']).set_index('qoi')
        assert s.loc['noisy', 'noise_variance_fraction'] == pytest.approx(1.0, rel=0.1)
        assert s.loc['signal', 'noise_variance_fraction'] < 0.01
        assert s.loc['noisy', 'median_mc_rel_err'] == pytest.approx(0.05, rel=0.05)
        assert s.loc['signal', 'n_runs'] == n

    def test_skips_missing_and_nan(self):
        df = pd.DataFrame({'a': [1.0, 2.0, np.nan], 'a_mc_std': [0.1, 0.1, 0.1],
                           'b': [1.0, 2.0, 3.0]})
        s = noise_summary(df, ['a', 'b', 'c'])
        assert list(s['qoi']) == ['a']
        assert s.loc[0, 'n_runs'] == 2


def test_driver_decodes_mc_std(tmp_path, monkeypatch):
    """The SimpleCSV decoder must request the _mc_std and seed columns."""
    import yaml
    import easyvvuq_openmc as e
    monkeypatch.chdir(_uq_dir)
    cfg_path = os.path.join(_uq_dir, 'config', 'model_config.yaml')
    with open(cfg_path) as fh:
        cfg = yaml.safe_load(fh)
    monkeypatch.setattr(e.uq, 'Campaign',
                        lambda **kw: type('C', (), {'set_sampler': lambda self, s: None,
                                                    '__init__': lambda self: None})())
    captured = {}
    real = e.uq.decoders.SimpleCSV

    def fake_decoder(**kw):
        captured.update(kw)
        return real(**kw)
    monkeypatch.setattr(e.uq.decoders, 'SimpleCSV', fake_decoder)
    e.prepare_uq_campaign(cfg, cfg_path, uq_params={'uq_scheme': 'pce', 'p_order': 1})
    cols = captured['output_columns']
    for q in cfg['output']['qoi']:
        assert q in cols and f'{q}_mc_std' in cols
    assert 'openmc_seed' in cols and 'pebble_seed' in cols


def test_save_mc_noise_summary(tmp_path):
    from easyvvuq_openmc import save_mc_noise_summary
    run_table = tmp_path / 'runs.csv'
    pd.DataFrame({'q': [1.0, 1.1, 0.9], 'q_mc_std': [0.1, 0.1, 0.1]}).to_csv(run_table, index=False)

    class C:
        campaign_dir = str(tmp_path / 'openmc_campaign_X_abc')
    os.makedirs(C.campaign_dir)
    path = save_mc_noise_summary(str(run_table), C(), ['q'])
    assert os.path.basename(path) == 'mc_noise_summary_openmc_campaign_X_abc.csv'
    assert pd.read_csv(path).loc[0, 'noise_variance_fraction'] == pytest.approx(1.0)
    assert save_mc_noise_summary(None, C(), ['q']) is None


def test_upper_bound_qois_get_no_fraction():
    df = pd.DataFrame({'tbm_net_inflow': [-3e-5, -2e-5, -4e-5],
                       'tbm_net_inflow_mc_std': [6e-5, 6e-5, 6e-5],
                       'tbm_heating': [100.0, 101.0, 99.0],
                       'tbm_heating_mc_std': [4.0, 4.0, 4.0]})
    s = noise_summary(df, ['tbm_net_inflow', 'tbm_heating']).set_index('qoi')
    assert np.isnan(s.loc['tbm_net_inflow', 'noise_variance_fraction'])
    assert 'upper bound' in s.loc['tbm_net_inflow', 'std_method']
    assert s.loc['tbm_heating', 'std_method'].startswith('exact')
    assert s.loc['tbm_heating', 'noise_variance_fraction'] == pytest.approx(16.0)
