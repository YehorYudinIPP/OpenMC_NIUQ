"""Tests for uq/tbm_tallies.py (no OpenMC needed: a stub module is injected)."""

import os
import sys
import types

import numpy as np
import pytest

_uq_dir = os.path.join(os.path.dirname(__file__), '..', 'uq')
if _uq_dir not in sys.path:
    sys.path.insert(0, os.path.abspath(_uq_dir))

import tbm_tallies  # noqa: E402
from tbm_tallies import TBM_QOIS, make_tbm_tallies, tbm_qois_from_statepoint  # noqa: E402


# ── Stub openmc ──────────────────────────────────────────────────────────────

class _Filter:
    def __init__(self, bins):
        self.bins = list(bins)


class _Tally:
    def __init__(self, name=''):
        self.name = name
        self.filters = []
        self.scores = []


@pytest.fixture()
def stub_openmc(monkeypatch):
    mod = types.ModuleType('openmc')
    mod.Tally = _Tally
    for cls in ('SurfaceFilter', 'CellFilter', 'CellFromFilter'):
        setattr(mod, cls, type(cls, (_Filter,), {}))
    monkeypatch.setitem(sys.modules, 'openmc', mod)
    return mod


class _SpTally:
    """Stub tally; std_dev defaults to 10% of |mean| per bin."""

    def __init__(self, mean, scores=None, std_dev=None):
        self.mean = np.asarray(mean, dtype=float)
        self.std_dev = (0.1 * np.abs(self.mean) if std_dev is None
                        else np.asarray(std_dev, dtype=float))
        self._scores = scores or []

    def get_values(self, scores, value='mean'):
        idx = [self._scores.index(s) for s in scores]
        return getattr(self, value)[..., idx]


class _StatePoint:
    def __init__(self, tallies):
        self._t = tallies

    def get_tally(self, name):
        return self._t[name]


# ── make_tbm_tallies ─────────────────────────────────────────────────────────

class TestMakeTbmTallies:
    def test_tally_definitions(self, stub_openmc):
        room, casing, inner = object(), object(), object()
        faces = [f'face{i}' for i in range(6)]
        tallies = {t.name: t for t in
                   make_tbm_tallies(room, casing, [casing, inner], faces)}

        assert set(tallies) == {'tbm_incident_flux', 'tbm_neutron_leakage',
                                'tbm_reactions', 'tbm_residence_time'}

        inc = tallies['tbm_incident_flux']
        assert inc.scores == ['current']
        assert [type(f).__name__ for f in inc.filters] == \
            ['CellFromFilter', 'CellFilter', 'SurfaceFilter']
        assert inc.filters[0].bins == [room] and inc.filters[1].bins == [casing]
        assert inc.filters[2].bins == faces

        leak = tallies['tbm_neutron_leakage']
        assert leak.filters[0].bins == [casing] and leak.filters[1].bins == [room]

    def test_incident_and_leakage_are_distinct(self, stub_openmc):
        room, casing = object(), object()
        t = {x.name: x for x in make_tbm_tallies(room, casing, [casing], list('abcdef'))}
        assert t['tbm_incident_flux'].filters[0].bins != \
            t['tbm_neutron_leakage'].filters[0].bins

    def test_reaction_and_residence_scores(self, stub_openmc):
        cells = [object(), object()]
        t = {x.name: x for x in make_tbm_tallies(object(), cells[0], cells, list('abcdef'))}
        assert t['tbm_reactions'].scores == ['absorption', '(n,2n)', '(n,3n)', '(n,4n)']
        assert t['tbm_reactions'].filters[0].bins == cells
        assert t['tbm_residence_time'].scores == ['inverse-velocity']


# ── tbm_qois_from_statepoint ─────────────────────────────────────────────────

def _statepoint(incident_bins, leakage_bins, rx_per_cell, residence):
    scores = ['absorption', '(n,2n)', '(n,3n)', '(n,4n)']
    return _StatePoint({
        'tbm_incident_flux': _SpTally(np.reshape(incident_bins, (-1, 1, 1))),
        'tbm_neutron_leakage': _SpTally(np.reshape(leakage_bins, (-1, 1, 1))),
        'tbm_reactions': _SpTally(np.reshape(rx_per_cell, (-1, 1, 4)), scores),
        'tbm_residence_time': _SpTally(np.reshape(residence, (-1, 1, 1))),
    })


class TestTbmQoisFromStatepoint:
    def test_signed_face_bins_are_summed_as_magnitudes(self):
        # Inward crossings through -x / -y / -z faces carry a negative sign
        incident = [+3e-3, -1e-3, -2e-4, +2e-4, -5e-5, +5e-5]
        leakage = [-1e-3, +2e-3, +1e-4, -1e-4, +4e-5, -4e-5]
        sp = _statepoint(incident, leakage, [[0, 0, 0, 0]], [0.0])
        q = tbm_qois_from_statepoint(sp)
        assert q['tbm_incident_flux'] == pytest.approx(np.abs(incident).sum())
        assert q['tbm_neutron_leakage'] == pytest.approx(np.abs(leakage).sum())
        assert q['tbm_net_inflow'] == pytest.approx(
            np.abs(incident).sum() - np.abs(leakage).sum())

    def test_balance_closes_for_consistent_numbers(self):
        # 2 cells; absorption 1.0e-3, (n,2n) 1e-4, (n,3n) 1e-5 -> mult 1.2e-4
        rx = [[6e-4, 6e-5, 1e-5, 0.0], [4e-4, 4e-5, 0.0, 0.0]]
        absorption, mult = 1.0e-3, 1.0e-4 + 2 * 1.0e-5
        j_out = 4.0e-3
        j_in = j_out + absorption - mult
        sp = _statepoint([j_in, 0, 0, 0, 0, 0], [0, -j_out, 0, 0, 0, 0], rx, [1e-9, 2e-9])
        q = tbm_qois_from_statepoint(sp)
        assert q['tbm_absorption'] == pytest.approx(absorption)
        assert q['tbm_neutron_multiplication'] == pytest.approx(mult)
        assert q['tbm_balance_residual'] == pytest.approx(0.0, abs=1e-15)
        assert q['tbm_neutron_residence_time'] == pytest.approx(3e-9)

    def test_returns_all_qois(self):
        sp = _statepoint([0] * 6, [0] * 6, [[0, 0, 0, 0]], [0])
        assert set(tbm_qois_from_statepoint(sp)) == set(TBM_QOIS)


# ── Integration with model scripts and configs ───────────────────────────────

def test_model_script_uses_shared_tallies():
    import openmc_model_run as mod
    assert mod.make_tbm_tallies is tbm_tallies.make_tbm_tallies
    assert mod.tbm_qois_with_std is tbm_tallies.tbm_qois_with_std


@pytest.mark.parametrize('cfg', ['model_config.yaml', 'model_config_monoblock.yaml'])
def test_configs_request_all_tbm_qois(cfg):
    import yaml
    with open(os.path.join(_uq_dir, 'config', cfg)) as fh:
        qois = yaml.safe_load(fh)['output']['qoi']
    assert set(TBM_QOIS) <= set(qois)
