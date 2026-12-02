"""Testes do modelo de Gomes et al. (2014) adaptado ao PR (util/gomes_soja_pr.py)."""
import numpy as np
import pytest

from util import gomes_soja_pr as G


def test_table3_has_southern_summer_peak_in_january():
    """Hemisferio sul: a radiacao no topo da atmosfera (Ac) e maior em janeiro que em julho."""
    jan, jul = G.table3_daily(-20, np.array([15, 196]))['Ac']
    assert jan > jul  # falha se o np.roll da Tabela 3 (Jul..Jun -> Jan..Dez) estiver errado
    assert jan == pytest.approx(G.table3_daily(-20, np.array([15.5]))['Ac'][0], rel=0.02)


def test_table3_interpolates_between_latitudes():
    a10, a20, a15 = (G.table3_daily(l, np.array([15]))['Ac'][0] for l in (-10, -20, -15))
    assert min(a10, a20) < a15 < max(a10, a20) or a15 == pytest.approx(a10, rel=0.05)


def test_eto_clear_tropical_day_is_about_five_mm():
    et = G.eto_penman_monteith(tmin=18.0, tmax=30.0, vap_hpa=18.0, irrad_j=22e6, wind=2.0,
                               lat=-24.0, elev=700.0, doy=np.array([15]))
    assert 4.0 < float(et[0]) < 7.0


def _fake_sample(T=190, rain=6.0):
    doy = (np.arange(T) + 244) % 365 + 1
    t = G.table3_daily(-24, doy)
    return {'Ac': t['Ac'], 'bc': t['bc'], 'bo': t['bo'], 'Rg': np.full(T, 450.0), 'Tm': np.full(T, 24.0),
            'De': np.full(T, 12.0), 'rain': np.full(T, rain), 'eto': np.full(T, 4.0)}


def test_qr_is_positive_and_grows_with_A():
    s = [_fake_sample()]
    low = G.simulate(s, {'A': 10.0})[0]
    high = G.simulate(s, {'A': 100.0})[0]
    assert 0 < low < high


def test_qr_with_stacked_input_matches_list_input():
    s = [_fake_sample(), _fake_sample(rain=1.0)]
    np.testing.assert_allclose(G.simulate(s, {}), G.simulate(G.stack_samples(s), {}))


def test_drier_season_gives_lower_yield():
    wet, dry = G.simulate([_fake_sample(rain=8.0), _fake_sample(rain=0.0)], {'TAW': 60.0})
    assert dry < wet


def test_grain_yield_is_qr_times_ic():
    assert G.grain_yield(np.array([10000.0]), {'IC': 0.3})[0] == pytest.approx(3000.0)
