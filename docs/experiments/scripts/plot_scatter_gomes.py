"""Scatter obs x sim: p15, rel15 + k por cluster, Gomes strict e Gomes extended (IC livre). Nivel e Y%."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = os.path.join(ROOT, "output", "soja_pr", "Optimization")
IMG = os.path.join(ROOT, "docs", "experiments", "img")
COL = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c", 3: "#d62728"}

def rel(df):
    df = df.sort_values(["point_id", "year"]).copy()
    for c in ("obs", "sim"):
        prev = df.groupby("point_id")[c].shift(1); yr = df.groupby("point_id")["year"].shift(1)
        df[c + "_rel"] = np.where(df["year"] - yr == 1, 1 - df[c] / prev, np.nan)
    return df.dropna(subset=["obs_rel", "sim_rel"])

def load(kind):
    r = pd.read_csv(f"{O}/cv_rel15/rescaled_predictions.csv"); r = r[r["fold"].str.startswith(kind)].assign(sim=lambda d: d["sim_kc"])
    return [("p15", pd.read_csv(f"{O}/cv_p15/{kind}_predictions_all.csv")), ("rel15 + k por cluster", r),
            ("Gomes strict", pd.read_csv(f"{O}/cv_gomes_strict/{kind}_predictions_all.csv")),
            ("Gomes extended", pd.read_csv(f"{O}/cv_gomes_extended/{kind}_predictions_all.csv"))]

for tag, isrel, lim in (("nivel", False, (500, 5500)), ("y_relativo", True, (-3, 1))):
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.5))
    for i, kind in enumerate(("spatial", "temporal")):
        for j, (name, df) in enumerate(load(kind)):
            ax = axs[i, j]; o, s = ("obs_rel", "sim_rel") if isrel else ("obs", "sim")
            d = rel(df) if isrel else df
            for c, g in d.groupby("cluster"):
                ax.scatter(g[o], g[s], s=5, alpha=.35, color=COL[c], label=f"cluster {c}", linewidths=0)
            ax.plot(lim, lim, "k--", lw=.8); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
            r = np.corrcoef(d[o], d[s])[0, 1]; rm = np.sqrt(np.mean((d[s] - d[o]) ** 2)); b = np.mean(d[s] - d[o])
            ax.set_title(f"{'CV espacial' if i == 0 else 'CV temporal'} | {name}\nr={r:.2f} RMSE={rm:.3g} vies={b:+.3g}", fontsize=9)
            ax.set_xlabel("Y% observado" if isrel else "observado (kg/ha)"); ax.set_ylabel("Y% simulado" if isrel else "simulado (kg/ha)")
    axs[0, 0].legend(markerscale=3, fontsize=7, loc="upper left")
    fig.suptitle("Variacao relativa Y% = 1 - Yi/Y(i-1)" if isrel else "Nivel (kg/ha)")
    fig.tight_layout(); out = os.path.join(IMG, f"scatter_gomes_{tag}.png"); fig.savefig(out, dpi=110); print(out)
