"""Tests for the seed-replicate noise study (uq/seed_replicates.py); no OpenMC needed."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

_uq_dir = os.path.join(os.path.dirname(__file__), '..', 'uq')
if _uq_dir not in sys.path:
    sys.path.insert(0, os.path.abspath(_uq_dir))

import seed_replicates as sr  # noqa: E402
from util.seeding import derive_run_seeds  # noqa: E402

CONFIG = {
    'geometry': {'pebble_radius': {'mean': 0.1, 'relative_stdev': 0.05},
                 'pebble_seed': None, 'tbm_width': 7.0},
    'materials': {'li_ceramic': {'density': {'mean': 3.43}}},
    'simulation': {'particles': 100, 'batches': 10, 'seed': 1, 'seed_mode': 'per_run',
                   'master_seed': None},
}


def test_nominal_inputs():
    assert sr.nominal_inputs(CONFIG) == {'geometry.pebble_radius': 0.1,
                                         'materials.li_ceramic.density': 3.43}


@pytest.mark.parametrize('vary', ['both', 'openmc', 'pebble'])
def test_replicate_seeds(vary):
    seeds = [sr.replicate_seeds(42, i, vary) for i in range(6)]
    openmc, pebble = zip(*seeds)
    assert len(set(openmc)) == (1 if vary == 'pebble' else 6)
    assert len(set(pebble)) == (1 if vary == 'openmc' else 6)
    assert seeds[3] == sr.replicate_seeds(42, 3, vary)          # reproducible
    if vary == 'both':
        assert seeds[3] == derive_run_seeds(42, 3)              # same streams as campaigns


def test_replicate_seeds_bad_mode():
    with pytest.raises(ValueError):
        sr.replicate_seeds(1, 0, 'nope')


def test_replicate_config_keeps_nominal_and_sets_seeds():
    cfg = sr.replicate_config(CONFIG, 7, 2, 'both', particles=400000)
    assert cfg['geometry']['pebble_radius'] == CONFIG['geometry']['pebble_radius']
    assert (cfg['simulation']['seed'], cfg['geometry']['pebble_seed']) == derive_run_seeds(7, 2)
    assert cfg['simulation']['seed_mode'] == 'fixed'
    assert cfg['simulation']['particles'] == 400000
    assert cfg['simulation']['batches'] == 10
    assert CONFIG['simulation']['seed'] == 1 and CONFIG['geometry']['pebble_seed'] is None


def _df(n=200, true_std=2.0, mc_std=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        'tritium_production_rate': 10 + rng.normal(0, true_std, n),
        'tritium_production_rate_mc_std': np.full(n, mc_std),
        'tbm_net_inflow': rng.normal(0, 1, n),
        'tbm_net_inflow_mc_std': np.full(n, 50.0),
    })


def test_compound_noise_summary():
    s = sr.compound_noise_summary(_df(), ['tritium_production_rate', 'tbm_net_inflow', 'missing'])
    assert list(s['qoi']) == ['tritium_production_rate', 'tbm_net_inflow']
    tbr = s.iloc[0]
    assert tbr['estimate_type'] == sr.ESTIMATE_TYPES['both']
    assert tbr['n_replicates'] == 200
    assert tbr['replicate_std'] == pytest.approx(2.0, rel=0.15)
    assert tbr['replicate_std_ci95_low'] < tbr['replicate_std'] < tbr['replicate_std_ci95_high']
    assert tbr['internal_mc_std_rms'] == pytest.approx(1.0)
    assert tbr['var_ratio_replicate_to_internal'] == pytest.approx(4.0, rel=0.3)
    assert tbr['excess_std'] == pytest.approx(np.sqrt(3.0), rel=0.2)
    # upper-bound internal std: replicate std valid, comparison not
    net = s.iloc[1]
    assert net['replicate_std'] == pytest.approx(1.0, rel=0.15)
    assert np.isnan(net['var_ratio_replicate_to_internal'])
    assert np.isnan(net['excess_std'])


def test_ci_width_for_eight_replicates():
    s = sr.compound_noise_summary(_df(n=8), ['tritium_production_rate'], vary='openmc')
    row = s.iloc[0]
    assert row['estimate_type'] == sr.ESTIMATE_TYPES['openmc']
    # chi-square, 7 dof: sigma in about [0.66, 2.04] x s
    assert row['replicate_std_ci95_low'] / row['replicate_std'] == pytest.approx(0.661, abs=0.01)
    assert row['replicate_std_ci95_high'] / row['replicate_std'] == pytest.approx(2.035, abs=0.01)


def test_excess_clipped_at_zero():
    s = sr.compound_noise_summary(_df(true_std=0.5, mc_std=1.0), ['tritium_production_rate'])
    assert s.iloc[0]['excess_std'] == 0.0
