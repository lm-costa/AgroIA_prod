"""
Validacao cruzada do modelo de Gomes et al. (2014) (util/gomes_soja_pr.py) com as MESMAS particoes
de cross_validation.py (mesma semente), para comparacao pareada com o WOFOST (p15, rel15).

  GOMES_VARIANT = strict (calibra A, eps, IC) | extended (A, eps, IC, a, b, c, TAW)
  GOMES_FIX_IC = valor (ex.: 0.26) fixa o IC, como no artigo (la e medido no campo; 0.26 = Tabela 1)
  GOMES_OBJECTIVE = level (RMSE em kg/ha, como no artigo) | relative (RMSE de Y%, + fator k de nivel)
Saida: output/soja_pr/Optimization/cv_gomes_<variant>[_relative]/  (predictions_all por modo, cv_summary.json)
Demais variaveis (CV_K, CV_BLOCKS, CV_TRAIN_CAP, CV_SEED, CV_YEARS, CV_MAX_EVAL) como em cross_validation.py.
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
env = os.environ.get
VARIANT, OBJECTIVE = env("GOMES_VARIANT", "strict"), env("GOMES_OBJECTIVE", "level")
FIX_IC = float(env("GOMES_FIX_IC", 0)) or None
K, BLOCKS, TRAIN_CAP, SEED = int(env("CV_K", 5)), int(env("CV_BLOCKS", 3)), int(env("CV_TRAIN_CAP", 50)), int(env("CV_SEED", 42))
MAX_EVAL = int(env("CV_MAX_EVAL", 1500))
Y0, Y1 = (int(x) for x in env("CV_YEARS", "2016-2024").split("-"))
WINDOW = 190  # dias a partir de 1 set (61 ate a semeadura + 7 emergencia + 120 de ciclo + folga)


def main():
    import nlopt, numpy as np, pandas as pd
    from util.SensitivityAnalyzer_soja_pr import SoyNetCDFDataLoader
    from util.utils_soja_pr import setup_paths_soja_pr, to_dry_matter, safra_ano_colheita, safe_elevation
    from util.cv_utils_soja_pr import (make_spatial_folds, make_year_blocks, relative_metrics, skill_metrics,
                                       stratified_sample, summarize_folds)
    from util import gomes_soja_pr as G
    from util.NLOPT_regional_relative_soja_pr import consecutive_pairs, relative_change

    paths = setup_paths_soja_pr()
    tag = f"gomes_{VARIANT}" + (f"_ic{FIX_IC:g}" if FIX_IC else "") + ("_relative" if OBJECTIVE == "relative" else "")
    out_root = os.path.join(paths['OPTIMIZATION'], f"cv_{tag}"); os.makedirs(out_root, exist_ok=True)
    loader = SoyNetCDFDataLoader(paths['COMPLETO'])
    pid = lambda f: os.path.basename(f)[len("point_id_"):-3]
    files_by_cluster, cluster_of = {}, {}
    for f in loader.nc_files:
        c = int(loader.get_point_info(f)['cluster_id'])
        files_by_cluster.setdefault(c, []).append(f)
        cluster_of[f] = c

    cache = {}
    def samples_of(f):
        if f in cache:
            return cache[f]
        info, w = loader.load_point_data(f)
        w = w.copy(); w['date'] = pd.to_datetime(w['date']); w = w.sort_values('date').reset_index(drop=True)
        w['safra'] = w['date'].apply(safra_ano_colheita)
        out = []
        for safra in sorted(w.loc[w['yield'].notna(), 'safra'].unique()):
            obs = to_dry_matter(float(np.mean(w.loc[w['safra'] == safra, 'yield'].dropna().values)))
            start = pd.Timestamp(year=int(safra) - 1, month=9, day=1)
            win = w[(w['date'] >= start) & (w['date'] < start + pd.Timedelta(days=WINDOW))]
            if obs <= 0 or len(win) != WINDOW or win[['IRRAD', 'TMIN', 'TMAX', 'VAP', 'RAIN', 'WIND']].isna().any().any():
                continue
            s = G.build_sample(win, info['latitude'], safe_elevation(info.get('elevation')), start)
            s.update(point_id=pid(f), cluster=cluster_of[f], year=int(safra), obs=obs)
            out.append(s)
        cache[f] = out
        return out

    def gather(files, years):
        return [s for f in files for s in samples_of(f) if (years is None or s['year'] in years)]

    names = tuple(n for n in (G.STRICT if VARIANT == "strict" else G.EXTENDED) if not (FIX_IC and n == "IC"))
    lo = np.array([G.PARAMS[n][1] for n in names]); hi = np.array([G.PARAMS[n][2] for n in names])
    x0 = np.array([(G.PARAMS[n][0] - G.PARAMS[n][1]) / (G.PARAMS[n][2] - G.PARAMS[n][1]) for n in names])
    to_params = lambda x: {**dict(zip(names, lo + np.clip(x, 0, 1) * (hi - lo))), **({'IC': FIX_IC} if FIX_IC else {})}

    def calibrate(train):
        obs = np.array([s['obs'] for s in train])
        st = G.stack_samples(train)
        pairs = consecutive_pairs(train) if OBJECTIVE == "relative" else None

        def f(x, grad):
            p = to_params(x)
            sim = G.grain_yield(G.simulate(st, p), p)
            if pairs is None:
                return float(np.sqrt(np.mean((sim - obs) ** 2)))
            if not np.all(np.isfinite(sim)) or np.any(sim <= 1.0):
                return 1e10
            e = [relative_change(sim[i], sim[j]) - relative_change(obs[i], obs[j]) for i, j in pairs]
            return float(np.sqrt(np.mean(np.square(e)))) if e else 1e10

        o = nlopt.opt(nlopt.LN_BOBYQA, len(names)); o.set_lower_bounds([0.0] * len(names)); o.set_upper_bounds([1.0] * len(names))
        o.set_min_objective(f); o.set_maxeval(MAX_EVAL); o.set_xtol_rel(1e-4)
        x = o.optimize(x0.copy())
        p = to_params(x)
        sim = G.grain_yield(G.simulate(st, p), p)
        k = float(obs.sum() / sim.sum()) if OBJECTIVE == "relative" else 1.0
        return p, k, o.last_optimum_value()

    def run_fold(name, train_files, train_years, test_files, test_years):
        train = gather(train_files, train_years)
        p, k, val = calibrate(train)
        test = gather(test_files, test_years)
        sim = G.grain_yield(G.simulate(test, p), p) * k
        pred = pd.DataFrame({'point_id': [s['point_id'] for s in test], 'cluster': [s['cluster'] for s in test],
                             'year': [s['year'] for s in test], 'obs': [s['obs'] for s in test], 'sim': sim})
        pred['fold'] = name
        pred.to_csv(os.path.join(out_root, f"{name}_predictions.csv"), index=False)
        rec = {'fold': name, 'params': p, 'k': k, 'train_objective': val, 'n_train': len(train), 'n_test': len(test),
               'calibrado': skill_metrics(pred)}
        print(f"[{name}] n treino {len(train)} | obj {val:.3f} | k {k:.3f} | " +
              ", ".join(f"{a} {b:.3g}" for a, b in p.items()) +
              f" | teste: rmse {rec['calibrado']['rmse']:.0f} bias {rec['calibrado']['bias']:+.0f} "
              f"r_temp {rec['calibrado']['r_temporal']:.2f}", flush=True)
        return rec, pred

    results = {}
    folds = make_spatial_folds(files_by_cluster, K, SEED)
    recs, preds = [], []
    for k_, test in enumerate(folds):
        held = set(test)
        pool = {c: [f for f in fl if f not in held] for c, fl in files_by_cluster.items()}
        r, p = run_fold(f"spatial_fold{k_}", stratified_sample(pool, TRAIN_CAP, SEED + k_), None, test, None)
        recs.append(r); preds.append(p)
    results['spatial'] = (recs, preds)
    base = stratified_sample(files_by_cluster, TRAIN_CAP, SEED)
    years = list(range(Y0, Y1 + 1))
    recs, preds = [], []
    for b, block in enumerate(make_year_blocks(years, BLOCKS)):
        r, p = run_fold(f"temporal_block{b}", base, set(years) - set(block), base, set(block))
        recs.append(r); preds.append(p)
    results['temporal'] = (recs, preds)

    summary = {}
    for kind, (recs, preds) in results.items():
        allp = pd.concat(preds, ignore_index=True)
        allp.to_csv(os.path.join(out_root, f"{kind}_predictions_all.csv"), index=False)
        # Willmott c e id = r*c (como no artigo), no agregado
        o_, s_ = allp['obs'].values, allp['sim'].values
        c = 1 - np.sum((s_ - o_) ** 2) / np.sum((np.abs(s_ - o_.mean()) + np.abs(o_ - o_.mean())) ** 2)
        r = np.corrcoef(o_, s_)[0, 1]
        summary[kind] = {'partitions': [{k: v for k, v in r_.items()} for r_ in recs],
                         'agregado_calibrado': skill_metrics(allp), 'agregado_relativo': relative_metrics(allp),
                         'por_particao_calibrado': summarize_folds([r_['calibrado'] for r_ in recs]),
                         'por_cluster': {str(c_): skill_metrics(g) for c_, g in allp.groupby('cluster')},
                         'willmott_c': float(c), 'id': float(r * c)}
    json.dump(summary, open(os.path.join(out_root, "cv_summary.json"), "w"), indent=2)
    print("FIM --", out_root, flush=True)


if __name__ == "__main__":
    main()
