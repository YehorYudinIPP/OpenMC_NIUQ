"""Tests for per-run seeding, seed persistence and the slide tables/units."""

import csv
import os
import sys

import pytest
import yaml

_uq_dir = os.path.join(os.path.dirname(__file__), '..', 'uq')
if _uq_dir not in sys.path:
    sys.path.insert(0, os.path.abspath(_uq_dir))

from util.Encoder import AdvancedYAMLEncoder  # noqa: E402
from util.seeding import (  # noqa: E402
    SEED_COLUMNS, derive_run_seeds, draw_master_seed, run_index_from_dir)

_BASE_CONFIG = os.path.join(_uq_dir, 'config', 'model_config.yaml')


# ── util.seeding ─────────────────────────────────────────────────────────────

class TestSeeding:
    def test_run_index_from_easyvvuq_dir(self):
        assert run_index_from_dir('/x/runs/runs_0-100000000/runs_0-1000000/run_17') == 17
        assert run_index_from_dir('/x/run_3/') == 3

    def test_run_index_fallback_is_stable(self, tmp_path):
        d = str(tmp_path / 'not_a_run_dir')
        assert run_index_from_dir(d) == run_index_from_dir(d)

    def test_seeds_reproducible_and_distinct(self):
        assert derive_run_seeds(42, 5) == derive_run_seeds(42, 5)
        seeds = {derive_run_seeds(42, i) for i in range(1, 201)}
        assert len(seeds) == 200                       # distinct per run
        assert derive_run_seeds(42, 1) != derive_run_seeds(43, 1)
        mc, peb = derive_run_seeds(42, 1)
        assert mc != peb
        assert all(0 < s <= 2**32 for pair in seeds for s in pair)

    def test_draw_master_seed(self):
        m = draw_master_seed()
        assert isinstance(m, int) and 0 <= m < 2**63


# ── Encoder writes per-run seeds ─────────────────────────────────────────────

class TestEncoderSeeding:
    def _encode(self, tmp_path, master_seed, run_name='run_4'):
        run_dir = tmp_path / run_name
        run_dir.mkdir()
        enc = AdvancedYAMLEncoder(
            _BASE_CONFIG, 'config.yaml',
            parameter_map={'geometry_pebble_radius': 'geometry.pebble_radius.mean'},
            type_conversions={'geometry_pebble_radius': float},
            master_seed=master_seed)
        enc.encode(params={'geometry_pebble_radius': 0.105}, target_dir=str(run_dir))
        with open(run_dir / 'config.yaml') as fh:
            return yaml.safe_load(fh), enc

    def test_seeds_written(self, tmp_path):
        cfg, _ = self._encode(tmp_path, 1234)
        mc, peb = derive_run_seeds(1234, 4)
        assert cfg['simulation']['seed'] == mc
        assert cfg['geometry']['pebble_seed'] == peb
        assert cfg['simulation']['master_seed'] == 1234
        assert cfg['simulation']['run_index'] == 4
        assert cfg['geometry']['pebble_radius']['mean'] == pytest.approx(0.105)

    def test_no_master_seed_keeps_template_seed(self, tmp_path):
        cfg, _ = self._encode(tmp_path, None)
        assert cfg['simulation']['seed'] == 1
        assert cfg['geometry'].get('pebble_seed') is None

    def test_restart_dict_round_trip(self, tmp_path):
        _, enc = self._encode(tmp_path, 99)
        clone = AdvancedYAMLEncoder.deserialize(enc.get_restart_dict())
        assert clone.master_seed == 99


# ── Model-side seed resolution ───────────────────────────────────────────────

class TestResolveSeeds:
    def test_pebble_seed_defaults_to_openmc_seed(self):
        from openmc_model_run import resolve_seeds
        assert resolve_seeds({'simulation': {'seed': 7}}) == (7, 7)

    def test_explicit_pebble_seed(self):
        from openmc_model_run import resolve_seeds
        cfg = {'simulation': {'seed': 7}, 'geometry': {'pebble_seed': 11}}
        assert resolve_seeds(cfg) == (7, 11)

    def test_pack_spheres_gets_seed(self):
        import types
        from openmc_model_run import _pack_spheres_seeded
        calls = []

        def pack_spheres(radius, region, pf=None, seed=None):
            calls.append(seed)
            return []
        fake = types.SimpleNamespace(model=types.SimpleNamespace(pack_spheres=pack_spheres))
        _pack_spheres_seeded(fake, 'region', 0.1, 0.3, 123)
        assert calls == [123]

    def test_pack_spheres_without_seed_kw(self):
        import random
        import types
        from openmc_model_run import _pack_spheres_seeded
        draws = []

        def pack_spheres(radius, region, pf=None):   # older OpenMC signature
            draws.append(random.random())
            return []
        fake = types.SimpleNamespace(model=types.SimpleNamespace(pack_spheres=pack_spheres))
        _pack_spheres_seeded(fake, 'r', 0.1, 0.3, 5)
        _pack_spheres_seeded(fake, 'r', 0.1, 0.3, 5)
        assert draws[0] == draws[1]


# ── Driver: master seed and run table ────────────────────────────────────────

class TestDriverSeeding:
    def test_fixed_mode(self):
        from easyvvuq_openmc import resolve_master_seed
        assert resolve_master_seed({'simulation': {'seed': 1}}) is None

    def test_per_run_draws_and_records(self):
        from easyvvuq_openmc import resolve_master_seed
        cfg = {'simulation': {'seed_mode': 'per_run', 'master_seed': None}}
        m = resolve_master_seed(cfg)
        assert isinstance(m, int) and cfg['simulation']['master_seed'] == m

    def test_per_run_uses_given(self):
        from easyvvuq_openmc import resolve_master_seed
        cfg = {'simulation': {'seed_mode': 'per_run', 'master_seed': 5}}
        assert resolve_master_seed(cfg) == 5

    def test_base_config_is_per_run(self):
        with open(_BASE_CONFIG) as fh:
            cfg = yaml.safe_load(fh)
        assert cfg['simulation']['seed_mode'] == 'per_run'

    def test_save_run_table(self, tmp_path, monkeypatch):
        import pandas as pd
        from easyvvuq_openmc import save_run_table
        df = pd.DataFrame({('run_id', 0): [1, 2], ('pebble_radius', 0): [0.1, 0.11],
                           ('openmc_seed', 0): [11, 22], ('pebble_seed', 0): [33, 44],
                           ('tritium_production_rate', 0): [1e-7, 2e-7]})

        class _Campaign:
            campaign_dir = str(tmp_path / 'openmc_campaign_TS_abc123')

            def get_collation_result(self):
                return df
        os.makedirs(_Campaign.campaign_dir)
        path = save_run_table(_Campaign())
        assert path == os.path.join(_Campaign.campaign_dir,
                                    'campaign_runs_openmc_campaign_TS_abc123.csv')
        with open(path) as fh:
            rows = list(csv.DictReader(fh))
        assert set(SEED_COLUMNS) <= set(rows[0])
        assert rows[1]['openmc_seed'] == '22'


# ── 5 uncertain parameters ───────────────────────────────────────────────────

def test_base_config_has_five_uncertain_parameters():
    from easyvvuq_openmc import discover_uncertain_parameters
    with open(_BASE_CONFIG) as fh:
        cfg = yaml.safe_load(fh)
    names = {s['name'] for s in discover_uncertain_parameters(cfg)}
    assert names == {'li_ceramic_density', 'li_ceramic_li6_enrichment',
                     'geometry_pebble_radius', 'geometry_packing_fraction',
                     'geometry_graphite_thickness'}


# ── Units, labels and tables ─────────────────────────────────────────────────

class TestUnitsAndTables:
    def test_units_match_openmc_tallies(self):
        from visualisation import _unit_for_qoi
        assert _unit_for_qoi('total_neutron_flux') == 'n·cm/source neutron'
        assert _unit_for_qoi('tbm_inner_flux') == 'n·cm/source neutron'
        assert _unit_for_qoi('tbm_incident_flux') == 'n/source neutron'
        assert _unit_for_qoi('tbm_neutron_leakage') == 'n/source neutron'
        assert _unit_for_qoi('tbm_neutron_residence_time') == 's/source neutron'
        for unit in map(_unit_for_qoi, ['total_neutron_flux', 'tbm_inner_flux',
                                        'tbm_incident_flux', 'tbm_neutron_leakage']):
            assert 'cm²' not in unit and not unit.endswith('/s')

    def test_all_config_qois_have_units_and_labels(self):
        from visualisation import _label_for_qoi, _unit_for_qoi
        with open(_BASE_CONFIG) as fh:
            qois = yaml.safe_load(fh)['output']['qoi']
        for q in qois:
            assert _unit_for_qoi(q), q
            assert _label_for_qoi(q) != q, q

    @pytest.mark.parametrize('name,label', [
        ('geometry_graphite_thickness', 'Target Graphite Thickness'),
        ('geometry_pebble_radius', 'Pebble Radius'),
        ('geometry_packing_fraction', 'Packing Fraction'),
        ('li_ceramic_li6_enrichment', r'$^{6}$Li Enrichment'),
        ('li_ceramic_density', r'Li$_2$TiO$_3$ Density'),
    ])
    def test_discovered_names_get_labels(self, name, label):
        from visualisation import _label_for_param
        assert _label_for_param(name) == label

    def test_parameter_table(self, tmp_path):
        from easyvvuq_openmc import discover_uncertain_parameters
        from visualisation import plot_parameter_table
        with open(_BASE_CONFIG) as fh:
            specs = discover_uncertain_parameters(yaml.safe_load(fh))
        png = plot_parameter_table(specs, str(tmp_path))
        assert os.path.exists(png)
        with open(tmp_path / 'parameter_table.csv') as fh:
            rows = {r['Parameter']: r for r in csv.DictReader(fh)}
        assert rows['li_ceramic_density']['Distribution'] == 'Normal, CoV 2%'
        assert rows['geometry_packing_fraction']['Distribution'] == 'Uniform, CoV 5%'
        assert rows['geometry_graphite_thickness']['Default'] == '0.7'

    def test_parameter_table_empty(self, tmp_path):
        from visualisation import plot_parameter_table
        assert plot_parameter_table([], str(tmp_path)) is None
