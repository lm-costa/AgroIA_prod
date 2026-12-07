"""Recalibracao estadual com limites fisiologicos, comparada direto (obs x sim) com v3_estado100.

Mesmos 101 municipios, safras, ranking de parametros, algoritmo e orcamento (1500). Muda so:
DVSEND e PERDL ficam no padrao da variedade (2.0 e 0.03) e SPAN fica em 23-40.
Argumento "cluster": um conjunto por cluster, nos municipios de v3_yield_tabelas.
Argumento "chuva60": limites originais (como v3_estado100), mas solo comeca seco (WAV 5) 60 dias antes
do plantio e e recarregado pela chuva. Saida: v5_chuva60/.
Retomavel (checkpoint por etapa). Saida: output/soja_pr/Optimization/v4_fisio[_cluster]/.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); os.chdir(ROOT)

FIXED_AT_DEFAULT = ('DVSEND', 'PERDL')
BOUNDS = {'SPAN': (23.0, 40.0)}  # inferior = padrao da variedade; superior = escolha nossa


def main():
    import nlopt
    import numpy as np
    import pandas as pd
    import util.NLOPT_regional_soja_pr as R
    from util.SensitivityAnalyzer_soja_pr import SoyNetCDFDataLoader
    from util.NLOPT_soja_pr import load_cluster_params_from_ranking
    from util.utils_soja_pr import setup_paths_soja_pr

    chuva = sys.argv[1:] == ['chuva60']
    fixed, limits = ((), {}) if chuva else (FIXED_AT_DEFAULT, BOUNDS)
    if chuva:  # herdado pelos processos-trabalhadores
        os.environ.update(SOJA_PR_WAV='5', SOJA_PR_SPINUP_DAYS='60')
    original = R.WOFOST_bounds
    R.WOFOST_bounds = lambda names: {**original(names), **{p: b for p, b in limits.items() if p in names}}

    paths = setup_paths_soja_pr()
    by_cluster = sys.argv[1:] == ['cluster']
    # (rotulo, rodada de referencia): os municipios de cada grupo sao os da rodada de referencia
    ref_run, groups = ('v3_yield_tabelas', ['0.0', '1.0', '2.0', '3.0']) if by_cluster else ('v3_estado100', ['PR'])
    tag = 'v5_chuva60' if chuva else 'v4_fisio_cluster' if by_cluster else 'v4_fisio'

    loader = SoyNetCDFDataLoader(paths['COMPLETO'])
    out = dict(paths, OPTIMIZATION=os.path.join(paths['OPTIMIZATION'], tag))
    os.makedirs(out['OPTIMIZATION'], exist_ok=True)
    if by_cluster:
        rankings = load_cluster_params_from_ranking(
            os.path.join(paths['RESULTS'], 'SA_ranking_by_cluster.json'), top_n=44)
    else:
        rankings = {'PR': R.load_overall_ranking(os.path.join(paths['RESULTS'], 'SA_MORRIS_overall_summary.csv'), top_n=44)}

    results = {ref_run: [], tag: []}
    for g in groups:
        name = f'OPT_REGIONAL_group{g}_yearly_metrics.csv'
        base = pd.read_csv(os.path.join(paths['OPTIMIZATION'], ref_run, name))
        ids = set(base.point_id)
        files = [f for f in loader.nc_files if int(os.path.basename(f)[len('point_id_'):-3]) in ids]
        assert len(files) == len(ids)
        ranking = rankings[float(g) if by_cluster else g]
        opt = R.SoyWOFOSTRegionalOptimizerPR(paths=out, nc_loader=loader, cluster_params={},
                                             algorithm=nlopt.LN_BOBYQA, max_eval=1500)
        res = opt.optimize_group(files, g, [p for p in ranking if p not in fixed], n_workers=8)
        opt.save_group_results(res)
        for run, d in ((ref_run, base), (tag, pd.read_csv(os.path.join(out['OPTIMIZATION'], name)))):
            results[run].append(d.assign(group=g))

    for run, parts in results.items():
        everything = pd.concat(parts)
        for g, d in list(everything.groupby('group')) + ([('todos', everything)] if by_cluster else []):
            o, s = d.dyield_obs, d.dyield_sim
            print(f"{run} {g}: n={len(d)} R2={np.corrcoef(o, s)[0, 1] ** 2:.3f} "
                  f"RMSE={np.sqrt(((s - o) ** 2).mean()):.0f} vies={(s - o).mean():+.0f}")


if __name__ == '__main__':
    main()
