"""CV espacial: (2) ensemble p15 + Gomes e (1) ancora no historico do municipio, a partir das predicoes salvas.
Ancora: pred = hist_obs * sim_i / hist_sim, com hist = safras ANTERIORES do mesmo municipio (media ou so a anterior)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from util.cv_utils_soja_pr import skill_metrics
O = os.path.join(ROOT, "output", "soja_pr", "Optimization")
KIND = sys.argv[1] if len(sys.argv) > 1 else "spatial"
key = ["point_id", "year"]
def ld(tag):
    return pd.read_csv(f"{O}/cv_{tag}/{KIND}_predictions_all.csv")[key + ["cluster", "obs", "sim"]]
r = pd.read_csv(f"{O}/cv_rel15/rescaled_predictions.csv"); r = r[r["fold"].str.startswith(KIND)]
src = {"p15": ld("p15"), "rel15+kc": r.assign(sim=r["sim_kc"])[key + ["cluster", "obs", "sim"]],
       "gomes_str": ld("gomes_strict"), "gomes_ext": ld("gomes_extended")}
base = src["p15"].rename(columns={"sim": "p15"})
for n in ("rel15+kc", "gomes_str", "gomes_ext"):
    base = base.merge(src[n][key + ["sim"]].rename(columns={"sim": n}), on=key)
assert len(base) == len(src["p15"])
base["ens_p15_ext"] = (base["p15"] + base["gomes_ext"]) / 2
base["ens_p15_str"] = (base["p15"] + base["gomes_str"]) / 2
base["ens_rel_ext"] = (base["rel15+kc"] + base["gomes_ext"]) / 2
base["ens_3"] = (base["p15"] + base["rel15+kc"] + base["gomes_ext"]) / 3
base["ens_4"] = (base["p15"] + base["rel15+kc"] + base["gomes_ext"] + base["gomes_str"]) / 4
models = ["p15", "rel15+kc", "gomes_str", "gomes_ext", "ens_p15_ext", "ens_p15_str", "ens_rel_ext", "ens_3", "ens_4"]
base = base.sort_values(key).reset_index(drop=True)

def anchor(df, m, mode):
    out = np.full(len(df), np.nan)
    for _, g in df.groupby("point_id"):
        for i, row in g.iterrows():
            prev = g[g["year"] < row["year"]]
            if mode == "last": prev = prev[prev["year"] == row["year"] - 1]
            if len(prev) == 0 or prev[m].mean() <= 0: continue
            out[i] = prev["obs"].mean() * row[m] / prev[m].mean()
    return out
anch = {}
for m in models:
    for mode in ("media", "last"):
        base[f"{m}|ancora_{mode}"] = anchor(base, m, "last" if mode == "last" else "mean")

def line(name, d, col):
    s = skill_metrics(pd.DataFrame({"point_id": d.point_id, "obs": d.obs, "sim": d[col], "cluster": d.cluster}))
    print(f"{name:28s} n={s['n']:5d} RMSE {s['rmse']:6.0f} vies {s['bias']:+5.0f} r {s['r']:.2f} r_temp {s['r_temporal']:.2f}")
    return s

print(f"##### CV {KIND} - sem ancora (todas as safras)")
for m in models: line(m, base, m)
for mode in ("media", "last"):
    sub = base.dropna(subset=[f"{m}|ancora_{mode}" for m in models])
    print(f"\n##### ancora no historico ({mode}); mesmo subconjunto, n={len(sub)} (safras com historico)")
    for m in models: line(m + " (sem ancora)", sub, m)
    for m in models: line(m + " + ancora", sub, f"{m}|ancora_{mode}")
    # bootstrap pareado por municipio: ancora vs p15 sem ancora, e ensemble vs p15
    rng = np.random.default_rng(0); groups = {p: g for p, g in sub.groupby("point_id")}; pts = np.array(list(groups))
    def rm(df, col): return float(np.sqrt(np.mean((df[col] - df["obs"]) ** 2)))
    for cmp in ("ens_p15_ext", "ens_3", "p15|ancora_" + mode, "ens_3|ancora_" + mode, "gomes_ext|ancora_" + mode):
        d = []
        for _ in range(300):
            samp = rng.choice(pts, len(pts), replace=True); df = pd.concat([groups[p] for p in samp])
            d.append(rm(df, cmp) - rm(df, "p15"))
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  RMSE {cmp} - p15: {rm(sub, cmp) - rm(sub, 'p15'):+.0f}  IC95 [{lo:+.0f}, {hi:+.0f}] {'*' if lo > 0 or hi < 0 else 'ns'}")
base.to_csv(os.path.join(O, f"ensemble_anchor_{KIND}.csv"), index=False)
