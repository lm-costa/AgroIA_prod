"""
Calibracao regional contra a VARIACAO RELATIVA entre safras consecutivas.

Alvo (sugestao de colega): Y% = 1 - Y_i / Y_(i-1), calculado por municipio para
safras consecutivas, igual para o observado e para o simulado. A razao cancela a
escala (kg de materia seca/ha do WOFOST x kg/ha do IBGE) e qualquer indice de
colheita constante entre anos, entao so a resposta entre safras e calibrada; o
NIVEL absoluto fica sem restricao e e avaliado a parte (metricas anuais em kg/ha).

Reaproveita todo o resto de SoyWOFOSTRegionalOptimizerPR (amostras, paralelismo,
etapas, checkpoint). Atencao: aqui `rmse_aggregated` e `last_linear_rmse` sao o RMSE
de Y% (adimensional), nao kg/ha; os logs que dizem "kg/ha" valem para o outro objetivo.
"""
import numpy as np

from util.NLOPT_regional_soja_pr import (FAILURE_TOLERANCE, MIN_PLAUSIBLE_YIELD,
                                         SoyWOFOSTRegionalOptimizerPR)


def consecutive_pairs(samples):
    """[(i, j)]: a amostra i e a safra imediatamente seguinte a amostra j, do mesmo municipio."""
    index = {(s['point_id'], s['year']): k for k, s in enumerate(samples)}
    return [(k, index[(s['point_id'], s['year'] - 1)])
            for k, s in enumerate(samples) if (s['point_id'], s['year'] - 1) in index]


def relative_change(current, previous):
    """Y% = 1 - Y_i / Y_(i-1)."""
    return 1.0 - current / previous


class SoyWOFOSTRegionalRelativeOptimizerPR(SoyWOFOSTRegionalOptimizerPR):
    """Calibracao regional minimizando o RMSE de Y% (observado x simulado)."""

    # RMSE adimensional: o limiar de 100 (kg/ha) interromperia na 1a etapa. 0 desliga a parada.
    early_stopping_threshold = 0.0

    def objective_function_regional(self, X, grad, context):
        model_params = self.extract_model_params(X, context['param_names'])
        model_params.update(context.get('fixed_params', {}))

        samples = context['years_data']
        pairs = context.setdefault('pairs', consecutive_pairs(samples))
        simulated = self._simulate_samples(model_params, samples)

        errors = []
        n_falhas = 0
        for i, j in pairs:
            sim_i, sim_j = simulated[i], simulated[j]
            if (not np.isfinite(sim_i) or not np.isfinite(sim_j)
                    or sim_i < MIN_PLAUSIBLE_YIELD or sim_j < MIN_PLAUSIBLE_YIELD):
                n_falhas += 1
                continue
            errors.append(relative_change(sim_i, sim_j)
                          - relative_change(samples[i]['target_yield'], samples[j]['target_yield']))

        if not pairs or not errors or (n_falhas / len(pairs)) > FAILURE_TOLERANCE:
            context['last_linear_rmse'] = None
            return 1e10

        rmse = float(np.sqrt(np.mean(np.square(errors))))
        context['last_linear_rmse'] = rmse
        return rmse
