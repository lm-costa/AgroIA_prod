"""CV espacial (folds ja existentes): (a) ensemble ponderado (NNLS nos outros folds), (b) ancora com correcao de
tendencia, (c) residuo do ensemble com covariaveis meteorologicas (ridge e GBM), treinado nos outros folds."""
import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from util.cv_utils_soja_pr import skill_metrics
from util.SensitivityAnalyzer_soja_pr import SoyNetCDFDataLoader
from util.utils_soja_pr import setup_paths_soja_pr
from util.utils_soja_pr import safra_ano_colheita
paths = setup_paths_soja_pr(); O = paths['OPTIMIZATION']
key = ["point_id", "year"]
d = pd.read_csv(f"{O}/ensemble_anchor_spatial.csv")
d["point_id"] = d["point_id"].astype(str)
folds = pd.concat([pd.read_csv(f"{O}/cv_p15/spatial_predictions_all.csv", dtype={"point_id": str})[key + ["fold"]]])
d = d.merge(folds, on=key); M = ["p15", "rel15+kc", "gomes_ext", "gomes_str"]
def rep(name, df, col):
    s = skill_metrics(pd.DataFrame({"point_id": df.point_id, "obs": df.obs, "sim": df[col], "cluster": df.cluster}))
    print(f"{name:34s} n={s['n']:5d} RMSE {s['rmse']:6.0f} vies {s['bias']:+5.0f} r {s['r']:.2f} r_temp {s['r_temporal']:.2f}")
rep("ens_3 (media simples)", d, "ens_3"); rep("ens_4 (media simples)", d, "ens_4")
# (a) NNLS por fold
d["ens_w"] = np.nan
for f in d.fold.unique():
    tr, te = d[d.fold != f], d.fold == f
    w, _ = nnls(tr[M].values, tr["obs"].values); d.loc[te, "ens_w"] = d.loc[te, M].values @ w
    print(f"  pesos fora de {f}: " + ", ".join(f"{m} {x:.2f}" for m, x in zip(M, w)))
rep("(a) ensemble ponderado (NNLS)", d, "ens_w")
# (b) ancora com tendencia (media historica + inclinacao do cluster nos anos anteriores)
d = d.sort_values(key).reset_index(drop=True)
def anchor_trend(df, m):
    out = np.full(len(df), np.nan)
    for c, gc in df.groupby("cluster"):
        for i, row in gc.iterrows():
            prev_c = gc[gc.year < row.year]
            if prev_c.year.nunique() >= 3:
                dm = prev_c.assign(o=prev_c.obs - prev_c.groupby("point_id").obs.transform("mean"))
                slope = np.polyfit(dm.year, dm.o, 1)[0]
            else: slope = 0.0
            prev = gc[(gc.point_id == row.point_id) & (gc.year < row.year)]
            if len(prev) == 0 or prev[m].mean() <= 0: continue
            base = prev.obs.mean() + slope * (row.year - prev.year.mean())
            out[i] = base * row[m] / prev[m].mean()
    return out
d["ens_4|trend"] = anchor_trend(d, "ens_4"); d["ens_3|trend"] = anchor_trend(d, "ens_3")
sub = d.dropna(subset=["ens_4|trend", "ens_4|ancora_media"])
print(f"\nsubconjunto com historico n={len(sub)}")
for col in ("ens_4", "ens_4|ancora_media", "ens_4|trend", "ens_3|ancora_media", "ens_3|trend"): rep("(b) " + col, sub, col)
# (c) covariaveis
loader = SoyNetCDFDataLoader(paths['COMPLETO']); rows = []
for f in loader.nc_files:
    pid = os.path.basename(f)[len("point_id_"):-3]
    if pid not in set(d.point_id): continue
    info, w = loader.load_point_data(f); w = w.copy(); w["date"] = pd.to_datetime(w["date"]); w["safra"] = w["date"].apply(safra_ano_colheita)
    w["rain"] = w["RAIN"] * 10; w["m"] = w.date.dt.month
    for s, g in w.groupby("safra"):
        r = {"point_id": pid, "year": int(s)}
        for mo in (11, 12, 1, 2, 3):
            gm = g[g.m == mo]
            if len(gm) < 20: r = None; break
            r.update({f"tmax{mo}": gm.TMAX.mean(), f"tmin{mo}": gm.TMIN.mean(), f"rain{mo}": gm.rain.sum(), f"rad{mo}": gm.IRRAD.mean() / 1e6})
        if r: rows.append(r)
cov = pd.DataFrame(rows); X = [c for c in cov.columns if c not in key]
dc = d.merge(cov, on=key).dropna(subset=X).reset_index(drop=True)
dc["res"] = dc.obs - dc["ens_3"]
for c in X: dc[c + "_a"] = dc[c] - dc.groupby("point_id")[c].transform("mean")  # anomalia do municipio
XA = [c + "_a" for c in X]
for name, feats in (("covariaveis brutas", X), ("anomalias (por municipio)", XA)):
    for mname, mk in (("ridge", lambda: RidgeCV(alphas=np.logspace(-1, 4, 15))),
                      ("GBM", lambda: GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0))):
        dc["p"] = np.nan
        for f in dc.fold.unique():
            tr, te = dc[dc.fold != f], dc.fold == f
            mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
            m = mk().fit((tr[feats] - mu) / sd, tr.res); dc.loc[te, "p"] = dc.loc[te, "ens_3"] + m.predict((dc.loc[te, feats] - mu) / sd)
        rep(f"(c) ens_3 + residuo {mname} / {name}", dc, "p")
rep("(c) ens_3 mesmo subconjunto", dc, "ens_3")
