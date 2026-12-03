"""
Segundo passo de NIVEL sobre uma CV ja feita (ex.: CV_OBJECTIVE=relative): um unico fator k por
particao, ajustado so no TREINO (k = soma(obs)/soma(sim), zera o vies no treino) e aplicado ao
teste. Reproduz as particoes de cross_validation.py (mesmos CV_TAG/K/BLOCKS/TRAIN_CAP/SEED/YEARS).

Uso: CV_TAG=rel15 python docs/experiments/scripts/level_rescale_cv.py
Saida: cv_<TAG>/rescaled_predictions.csv e rescaled_summary.json
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
env = os.environ.get
TAG = env("CV_TAG", "rel15")
K, BLOCKS, TRAIN_CAP, SEED = int(env("CV_K", 5)), int(env("CV_BLOCKS", 3)), int(env("CV_TRAIN_CAP", 50)), int(env("CV_SEED", 42))
WORKERS, Y0, Y1 = int(env("CV_WORKERS", 8)), *(int(x) for x in env("CV_YEARS", "2016-2024").split("-"))


def main():
    import nlopt, pandas as pd
    from util.SensitivityAnalyzer_soja_pr import SoyNetCDFDataLoader
    from util.NLOPT_regional_soja_pr import MIN_PLAUSIBLE_YIELD, SoyWOFOSTRegionalOptimizerPR, skip_pcse_forced_gc
    from util.utils_soja_pr import setup_paths_soja_pr
    from util.cv_utils_soja_pr import (make_spatial_folds, make_year_blocks, relative_metrics, skill_metrics,
                                       stratified_sample)
    paths = setup_paths_soja_pr()
    root = os.path.join(paths['OPTIMIZATION'], f"cv_{TAG}")
    loader = SoyNetCDFDataLoader(paths['COMPLETO'])
    files_by_cluster, cluster_of = {}, {}
    for f in loader.nc_files:
        c = int(loader.get_point_info(f)['cluster_id'])
        files_by_cluster.setdefault(c, []).append(f)
        cluster_of[os.path.basename(f)[len("point_id_"):-3]] = c
    opt = SoyWOFOSTRegionalOptimizerPR(paths=dict(paths), nc_loader=loader, cluster_params={},
                                       algorithm=nlopt.LN_BOBYQA, max_eval=1)

    def params_of(name):
        row = pd.read_csv(os.path.join(root, name, "OPT_REGIONAL_groupPR_params.csv")).iloc[0]
        return {k: float(v) for k, v in row.items() if k not in ('group_label', 'n_municipios')}

    def simulate(params, files, years):
        rows = []
        with skip_pcse_forced_gc(True):
            for f in files:
                info, wdf = loader.load_point_data(f)
                yd = [y for y in opt.prepare_multiyear_context(info, wdf, info['point_id'])
                      if y['target_yield'] > 0 and (years is None or y['year'] in years)]
                if not yd:
                    continue
                m = opt._calculate_yearly_metrics(params, yd)
                for y in yd:
                    if os.path.exists(y['agro_temp_file']):
                        os.remove(y['agro_temp_file'])
                rows.append(pd.DataFrame({'point_id': info['point_id'], 'year': m['year'],
                                          'cluster': cluster_of[str(info['point_id'])],
                                          'obs': m['dyield_obs'], 'sim': m['dyield_sim']}))
        return pd.concat(rows, ignore_index=True)

    jobs = []  # (nome, treino, anos_treino, teste, anos_teste)
    folds = make_spatial_folds(files_by_cluster, K, SEED)
    for k, test in enumerate(folds):
        held = set(test)
        pool = {c: [f for f in fl if f not in held] for c, fl in files_by_cluster.items()}
        jobs.append((f"spatial_fold{k}", stratified_sample(pool, TRAIN_CAP, SEED + k), None, test, None))
    base = stratified_sample(files_by_cluster, TRAIN_CAP, SEED)
    years = list(range(Y0, Y1 + 1))
    for b, block in enumerate(make_year_blocks(years, BLOCKS)):
        jobs.append((f"temporal_block{b}", base, set(years) - set(block), base, set(block)))

    out = []
    for name, train, ty, test, tey in jobs:
        params = params_of(name)
        tr = simulate(params, train, ty)
        # Falha (NaN, ou TWSO ~ 0) somaria o observado sem somar o simulado e inflaria o k.
        ok = tr['sim'] >= MIN_PLAUSIBLE_YIELD
        n_drop, tr = int((~ok).sum()), tr[ok]
        k = tr['obs'].sum() / tr['sim'].sum()
        pred = pd.read_csv(os.path.join(root, name, "predictions.csv"))
        pred['sim_k'] = pred['sim'] * k
        # k por cluster (so do treino); cluster sem treino usa o k global
        kc = (tr.groupby('cluster')['obs'].sum() / tr.groupby('cluster')['sim'].sum()).to_dict()
        pred['k_cluster'] = pred['cluster'].map(kc).fillna(k)
        pred['sim_kc'] = pred['sim'] * pred['k_cluster']
        pred['fold'], pred['k'] = name, k
        out.append(pred)
        print(f"[{name}] k = {k:.3f} (n treino {len(tr)}, {n_drop} falhas descartadas)", flush=True)
    allp = pd.concat(out, ignore_index=True)
    allp.to_csv(os.path.join(root, "rescaled_predictions.csv"), index=False)
    summ = {}
    for kind in ('spatial', 'temporal'):
        p = allp[allp['fold'].str.startswith(kind)]
        summ[kind] = {'k_por_particao': p.groupby('fold')['k'].first().round(4).to_dict(),
                      'sem_k': skill_metrics(p), 'com_k': skill_metrics(p.assign(sim=p['sim_k'])),
                      'com_k_cluster': skill_metrics(p.assign(sim=p['sim_kc'])),
                      'relativo': relative_metrics(p.assign(sim=p['sim_k']))}
        print(kind, {a: {m: round(v, 3) for m, v in d.items()} for a, d in summ[kind].items() if a not in ('k_por_particao', 'relativo')}, flush=True)
    json.dump(summ, open(os.path.join(root, "rescaled_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
