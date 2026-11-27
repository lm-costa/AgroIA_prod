"""Objetivo relativo Y% = 1 - Y_i/Y_(i-1): pares consecutivos, invariancia de escala e falhas."""
import numpy as np
import pandas as pd
import pytest

import util.NLOPT_regional_relative_soja_pr as rel
from util.cv_utils_soja_pr import relative_metrics


def _samples(targets_by_point):
    out = []
    for pid, years in targets_by_point.items():
        for year, target in years.items():
            out.append({'point_id': pid, 'year': year, 'target_yield': target})
    return out


def _optimizer(sim_by_key):
    opt = object.__new__(rel.SoyWOFOSTRegionalRelativeOptimizerPR)
    opt._simulate_samples = lambda params, samples: [sim_by_key[(s['point_id'], s['year'])] for s in samples]
    opt.extract_model_params = lambda X, names: dict(zip(names, X))
    return opt


def _context(samples):
    return {'param_names': ['TDWI'], 'fixed_params': {}, 'years_data': samples}


def test_pairs_are_consecutive_years_of_the_same_point_only():
    samples = _samples({'a': {2016: 1, 2017: 1, 2019: 1}, 'b': {2017: 1, 2018: 1}})
    pairs = [(samples[i]['point_id'], samples[i]['year'], samples[j]['year']) for i, j in rel.consecutive_pairs(samples)]
    assert sorted(pairs) == [('a', 2017, 2016), ('b', 2018, 2017)]  # 2019 sem 2018: sem par


def test_relative_change_definition():
    assert rel.relative_change(80.0, 100.0) == pytest.approx(0.2)
    assert rel.relative_change(120.0, 100.0) == pytest.approx(-0.2)


def test_perfect_relative_fit_is_zero_even_with_wrong_level():
    targets = {'a': {2016: 3000.0, 2017: 2400.0, 2018: 3300.0}}
    sims = {('a', y): v * 1.7 for y, v in targets['a'].items()}  # nivel errado, razao certa
    samples = _samples(targets)
    assert _optimizer(sims).objective_function_regional([1.0], None, _context(samples)) == pytest.approx(0.0)


def test_objective_is_invariant_to_scale_of_the_simulation():
    targets = {'a': {2016: 3000.0, 2017: 2400.0, 2018: 3300.0}}
    base = {('a', 2016): 2800.0, ('a', 2017): 2600.0, ('a', 2018): 3000.0}
    samples = _samples(targets)
    v1 = _optimizer(base).objective_function_regional([1.0], None, _context(samples))
    v2 = _optimizer({k: v * 0.45 * 1000 for k, v in base.items()}).objective_function_regional([1.0], None, _context(samples))
    assert v1 == pytest.approx(v2) and v1 > 0


def test_wrong_year_to_year_response_is_penalized():
    targets = {'a': {2016: 3000.0, 2017: 2000.0}}      # queda de 33%
    samples = _samples(targets)
    flat = _optimizer({('a', 2016): 3000.0, ('a', 2017): 3000.0}).objective_function_regional([1.0], None, _context(samples))
    right = _optimizer({('a', 2016): 3000.0, ('a', 2017): 2000.0}).objective_function_regional([1.0], None, _context(samples))
    assert right < flat


@pytest.mark.parametrize("bad", [np.nan, np.inf, 10.0])
def test_invalid_simulation_in_too_many_pairs_is_a_failure(bad):
    samples = _samples({'a': {2016: 3000.0, 2017: 2500.0}})
    sims = {('a', 2016): 3000.0, ('a', 2017): bad}
    ctx = _context(samples)
    assert _optimizer(sims).objective_function_regional([1.0], None, ctx) == 1e10
    assert ctx['last_linear_rmse'] is None


def test_no_consecutive_pairs_is_a_failure_not_a_zero():
    samples = _samples({'a': {2016: 3000.0, 2018: 2500.0}})
    sims = {('a', 2016): 3000.0, ('a', 2018): 2500.0}
    assert _optimizer(sims).objective_function_regional([1.0], None, _context(samples)) == 1e10


def test_relative_metrics_pairs_within_fold_and_point_only():
    df = pd.DataFrame({
        'fold': ['f0'] * 4 + ['f1'] * 2, 'point_id': ['a'] * 4 + ['a'] * 2,
        'year': [2016, 2017, 2018, 2020, 2019, 2020],
        'obs': [100.0, 80.0, 100.0, 90.0, 100.0, 70.0],
        'sim': [100.0, 80.0, 100.0, 90.0, 100.0, 90.0]})
    out = relative_metrics(df, group=('fold', 'point_id'))
    # pares: f0 2017/2016 e 2018/2017 (2020 sem 2019 no f0); f1 2020/2019 => n = 3
    assert out['n'] == 3
    assert out['rmse'] == pytest.approx(np.sqrt(((0.1 - 0.3) ** 2) / 3), rel=1e-6)


def test_relative_objective_does_not_early_stop_on_dimensionless_rmse():
    from util.NLOPT_regional_relative_soja_pr import SoyWOFOSTRegionalRelativeOptimizerPR
    from util.NLOPT_regional_soja_pr import SoyWOFOSTRegionalOptimizerPR
    assert SoyWOFOSTRegionalOptimizerPR.early_stopping_threshold == 100
    assert SoyWOFOSTRegionalRelativeOptimizerPR.early_stopping_threshold == 0.0
