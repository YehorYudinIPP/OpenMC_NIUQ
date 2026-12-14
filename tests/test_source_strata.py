"""Tests for stratified source sampling helpers (uq/openmc_model_run.py); no OpenMC needed."""

import os
import sys

import numpy as np
import pytest

_uq_dir = os.path.join(os.path.dirname(__file__), '..', 'uq')
if _uq_dir not in sys.path:
    sys.path.insert(0, os.path.abspath(_uq_dir))

import openmc_model_run as m  # noqa: E402


def _cfg(half_width=15.0, near_fraction=0.5, y=-42.0, wh_r=50.0):
    return {'geometry': {'wh_r': wh_r, 'li_thickness': 0.02, 'tbm_position_y': y},
            'simulation': {'source_strata': {'enabled': True, 'half_width': half_width,
                                             'near_fraction': near_fraction}}}


def _area(boxes):
    return sum((hi[0] - lo[0]) * (hi[1] - lo[1]) for lo, hi in boxes)


def test_source_box():
    lo, hi = m.source_box(_cfg())
    assert lo == (-49.0, -49.0, -0.01) and hi == (49.0, 49.0, 0.01)


def test_strata_partition_box():
    strata = m.source_strata(_cfg())
    near, far = strata
    assert near['name'] == 'near' and far['name'] == 'far'
    assert near['boxes'] == [((-15.0, -49.0, -0.01), (15.0, -27.0, 0.01))]   # clipped at y=-49
    assert _area(near['boxes']) == pytest.approx(30 * 22)
    assert near['probability'] + far['probability'] == pytest.approx(1.0)
    assert _area(near['boxes']) + _area(far['boxes']) == pytest.approx(98 * 98)
    assert near['probability'] == pytest.approx(660 / 9604)
    assert near['fraction'] + far['fraction'] == pytest.approx(1.0)
    assert len(far['boxes']) == 3                  # nothing below the clipped square
    # far boxes are disjoint from the near square and from each other
    boxes = near['boxes'] + far['boxes']
    for i, (a0, a1) in enumerate(boxes):
        for b0, b1 in boxes[i + 1:]:
            ox = min(a1[0], b1[0]) - max(a0[0], b0[0])
            oy = min(a1[1], b1[1]) - max(a0[1], b0[1])
            assert ox <= 0 or oy <= 0


def test_strata_interior_square_has_four_far_boxes():
    strata = m.source_strata(_cfg(half_width=10.0, y=0.0))
    assert len(strata[1]['boxes']) == 4
    assert strata[0]['probability'] == pytest.approx(400 / 9604)


@pytest.mark.parametrize('f', [0.0, 1.0, 1.5])
def test_bad_fraction(f):
    with pytest.raises(ValueError):
        m.source_strata(_cfg(near_fraction=f))


def test_stratum_seeds_distinct_and_reproducible():
    s = [m.stratum_seed(123, k) for k in range(2)]
    assert s[0] != s[1] and s == [m.stratum_seed(123, k) for k in range(2)]
    assert all(0 < x <= 2 ** 32 for x in s)


def test_combine_strata():
    r = m.combine_strata([(0.1, {'q': 10.0, 'q_mc_std': 1.0}),
                          (0.9, {'q': 1.0, 'q_mc_std': 0.2})], ['q'])
    assert r['q'] == pytest.approx(1.9)
    assert r['q_mc_std'] == pytest.approx(np.sqrt(0.01 + 0.0324))


def test_diagnostics_gain():
    # near: p=0.1, all signal; far: no signal, no variance
    strata = [{'name': 'near', 'probability': 0.1, 'fraction': 0.5},
              {'name': 'far', 'probability': 0.9, 'fraction': 0.5}]
    N = 1_000_000
    v_near = 4.0                                   # per-history variance in near stratum
    res = [{'q': 10.0, 'q_mc_std': np.sqrt(v_near / (0.5 * N))},
           {'q': 0.0, 'q_mc_std': 0.0}]
    row = m.strata_diagnostics(strata, res, N, ['q'])[0]
    assert row['value'] == pytest.approx(1.0)
    assert row['near_share_of_value'] == pytest.approx(1.0)
    assert row['optimal_near_fraction'] == pytest.approx(1.0)
    v_unb = 0.1 * v_near + 0.1 * 9.0 ** 2 + 0.9 * 1.0 ** 2      # within + between strata
    assert row['gain_used_split'] == pytest.approx(v_unb / (0.01 * v_near / 0.5))
    assert row['gain_optimal_split'] == pytest.approx(v_unb / (0.01 * v_near))


def test_source_strengths_sum_to_one():
    # OpenMC scales tallies by the total source strength (bug seen 2026-12-14:
    # strength = area 9604 cm^2 scaled every QoI by 9604)
    assert m.source_strengths([((-49, -49, 0), (49, 49, 1))]) == [1.0]
    w = m.source_strengths(m.source_strata(_cfg())[1]['boxes'])
    assert sum(w) == pytest.approx(1.0)
    assert len(w) == 3 and all(x > 0 for x in w)


# ── Wheel (disk) source and local TBR ────────────────────────────────────────

def test_source_shape_default_and_validation():
    assert m.source_shape({}) == 'square'               # old configs reproduce
    assert m.source_shape({'simulation': {'source_shape': 'disk'}}) == 'disk'
    with pytest.raises(ValueError):
        m.source_shape({'simulation': {'source_shape': 'ring'}})


def test_source_disk_radius():
    cfg = _cfg()
    assert m.source_disk(cfg) == (49.0, -0.01, 0.01)
    cfg['simulation']['source_radius'] = 30.0
    assert m.source_disk(cfg)[0] == 30.0
    cfg['simulation']['source_radius'] = 60.0
    with pytest.raises(ValueError):
        m.source_disk(cfg)


def test_disk_strata_partition_disk():
    cfg = _cfg()
    cfg['simulation']['source_shape'] = 'disk'
    near, far = m.source_strata(cfg)
    assert near['probability'] + far['probability'] == pytest.approx(1.0)
    (r0, r1, p0, p1, z0, z1), = near['sectors']
    assert (r0, r1) == (27.0, 49.0)
    assert (p0 + p1) / 2 == pytest.approx(-np.pi / 2)            # centred on the TBM
    assert (p1 - p0) * 42.0 == pytest.approx(30.0)               # +-15 cm arc at r = 42
    assert near['probability'] == pytest.approx(
        m.sector_area(27, 49, 0, 30 / 42) / (np.pi * 49 ** 2))
    assert len(far['sectors']) == 2                               # inner disk + rest of annulus
    total = sum(m.sector_area(a, b, p, q) for a, b, p, q, _, _ in near['sectors'] + far['sectors'])
    assert total == pytest.approx(np.pi * 49 ** 2)


def test_disk_strata_outer_ring_when_sector_inside():
    cfg = _cfg(half_width=5.0)
    cfg['simulation']['source_shape'] = 'disk'
    near, far = m.source_strata(cfg)
    assert near['sectors'][0][:2] == (37.0, 47.0)
    assert len(far['sectors']) == 3


class _Tally:
    def __init__(self, mean, std):
        self.mean, self.std_dev = np.array([mean]), np.array([std])


class _SP:
    def get_tally(self, name):
        assert name == 'tritium_production'
        return _Tally(3.0e-6, 3.0e-8)                   # 1 %


def test_local_tbr():
    r = m.local_tbr(_SP(), {'tbm_incident_flux': 2.0e-3}, {'tbm_incident_flux': 1.5e-5})
    assert r['tbr_local'] == pytest.approx(1.5e-3)
    assert r['tbr_local_mc_std'] == pytest.approx(1.5e-3 * np.hypot(0.01, 0.0075))


def test_local_tbr_failure_is_nan():
    r = m.local_tbr(_SP(), {'tbm_incident_flux': 2.0e-3}, {})
    assert np.isnan(r['tbr_local']) and np.isnan(r['tbr_local_mc_std'])


def test_combine_strata_ratio_qoi_recomputed():
    r1 = {'tritium_production_rate': 4.0, 'tritium_production_rate_mc_std': 0.0,
          'tbm_incident_flux': 2.0, 'tbm_incident_flux_mc_std': 0.0, 'tbr_local': 2.0}
    r2 = {'tritium_production_rate': 1.0, 'tritium_production_rate_mc_std': 0.0,
          'tbm_incident_flux': 4.0, 'tbm_incident_flux_mc_std': 0.0, 'tbr_local': 0.25}
    qs = ['tritium_production_rate', 'tbm_incident_flux', 'tbr_local']
    c = m.combine_strata([(0.5, r1), (0.5, r2)], qs)
    assert c['tbr_local'] == pytest.approx(2.5 / 3.0)      # ratio of sums, not sum of ratios
    assert 'tbr_local' not in [r['qoi'] for r in m.strata_diagnostics(
        [{'name': 'near', 'probability': .5, 'fraction': .5},
         {'name': 'far', 'probability': .5, 'fraction': .5}], [r1, r2], 100, qs)]
