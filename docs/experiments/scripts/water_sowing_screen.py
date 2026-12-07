"""Triagem de agua inicial e data de plantio: parametros de v3_estado100 FIXOS, mesmas amostras.

So mostra o que muda sem recalibrar (R2 quase nao depende do nivel); a melhor opcao deve ser recalibrada.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from multiprocessing import Pool

KEYS = ('SOJA_PR_SOWING_MONTH', 'SOJA_PR_SOWING_DAY', 'SOJA_PR_WAV', 'SOJA_PR_SPINUP_DAYS')
VARIANTS = {  # nome: (mes, dia, WAV, dias antes do plantio)
    'base (1/11, WAV 100)': (11, 1, None, None),
    'WAV 10': (11, 1, 10, None), 'WAV 5': (11, 1, 5, None),
    'chuva 30 d antes': (11, 1, 5, 30), 'chuva 60 d antes': (11, 1, 5, 60),
    'plantio 1/10': (10, 1, None, None), 'plantio 15/10': (10, 15, None, None),
    'plantio 15/11': (11, 15, None, None), 'plantio 1/12': (12, 1, None, None),
}


def run(args):
    name, values, ids = args
    for k, v in zip(KEYS, values):
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = str(v)
    import glob
    import pandas as pd
    from util.SensitivityAnalyzer_soja_pr import SoyNetCDFDataLoader
    from util.NLOPT_regional_soja_pr import SoyWOFOSTRegionalOptimizerPR, skip_pcse_forced_gc
    from util.utils_soja_pr import setup_paths_soja_pr
    paths = setup_paths_soja_pr()
    loader = SoyNetCDFDataLoader(paths['COMPLETO'])
    opt = SoyWOFOSTRegionalOptimizerPR(paths, loader, {}, algorithm=0, max_eval=1)
    row = pd.read_csv(glob.glob(os.path.join(paths['OPTIMIZATION'], 'v3_estado100', '*params.csv'))[0]).iloc[0]
    params = {k: float(v) for k, v in row.items() if k not in ('group_label', 'n_municipios')}
    files = [os.path.join(paths['COMPLETO'], f'point_id_{i}.nc') for i in ids]
    out = []
    with skip_pcse_forced_gc(True):
        for s in opt.prepare_regional_samples(files):
            sim = opt.run_wofost_simulation(params, s['parameters'], s['weather'], s['agromanagement'])
            out.append((name, s['point_id'], s['year'], s['target_yield'], sim))
    return out


def main():
    import numpy as np
    import pandas as pd
    base = pd.read_csv('output/soja_pr/Optimization/v3_estado100/OPT_REGIONAL_groupPR_yearly_metrics.csv')
    ids = [int(i) for i in sorted(base.point_id.unique())]
    with Pool(8, maxtasksperchild=1) as pool:
        rows = [r for part in pool.map(run, [(n, v, ids) for n, v in VARIANTS.items()], chunksize=1) for r in part]
    d = pd.DataFrame(rows, columns=['variante', 'point_id', 'year', 'obs', 'sim'])
    os.makedirs('output/soja_pr/Optimization/screen_agua_plantio', exist_ok=True)
    d.to_csv('output/soja_pr/Optimization/screen_agua_plantio/predictions.csv', index=False)
    for name in VARIANTS:
        t = d[(d.variante == name)]
        ok = t[t.sim > 100]
        o, s = ok.obs, ok.sim
        an = lambda c: ok[c] - ok.groupby('point_id')[c].transform('mean')
        print(f"{name:22s} n={len(ok)} falhas={len(t) - len(ok)} R2={np.corrcoef(o, s)[0, 1] ** 2:.3f} "
              f"r_temporal={np.corrcoef(an('obs'), an('sim'))[0, 1]:.3f} "
              f"RMSE={np.sqrt(((s - o) ** 2).mean()):.0f} vies={(s - o).mean():+.0f}")


if __name__ == '__main__':
    main()
