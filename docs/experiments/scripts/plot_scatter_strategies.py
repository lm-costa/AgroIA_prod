"""Scatter obs x sim: p15 (objetivo de nivel) x rel15 + k (objetivo relativo + fator de nivel). Nivel e Y%."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = os.path.join(ROOT, "output", "soja_pr", "Optimization")
IMG = os.path.join(ROOT, "docs", "experiments", "img"); os.makedirs(IMG, exist_ok=True)
COL = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c", 3: "#d62728"}

def rel(df):
    df = df.sort_values(["point_id", "year"]).copy()
    for c in ("obs", "sim"):
        prev = df.groupby("point_id")[c].shift(1)
        yr = df.groupby("point_id")["year"].shift(1)
        df[c + "_rel"] = np.where(df["year"] - yr == 1, 1 - df[c] / prev, np.nan)
    return df.dropna(subset=["obs_rel", "sim_rel"])

def panel(ax, df, sim, obs, title, lim):
    for c, g in df.groupby("cluster"):
        ax.scatter(g[obs], g[sim], s=6, alpha=.35, color=COL[c], label=f"cluster {c}", linewidths=0)
    ax.plot(lim, lim, "k--", lw=.8)
    r = np.corrcoef(df[obs], df[sim])[0, 1]
    rmse = np.sqrt(np.mean((df[sim] - df[obs]) ** 2)); bias = np.mean(df[sim] - df[obs])
    ax.set_title(f"{title}\nr={r:.2f}  RMSE={rmse:.3g}  vies={bias:+.3g}", fontsize=9)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")

for tag_fig, kind_vars in (("nivel", None), ("y_relativo", True)):
    fig, axs = plt.subplots(2, 2, figsize=(9, 9))
    for i, kind in enumerate(("spatial", "temporal")):
        p15 = pd.read_csv(f"{O}/cv_p15/{kind}_predictions_all.csv")
        r15 = pd.read_csv(f"{O}/cv_rel15/rescaled_predictions.csv")
        r15 = r15[r15["fold"].str.startswith(kind)].assign(sim=lambda d: d["sim_k"])
        for j, (name, df) in enumerate((("p15 (objetivo de nivel)", p15), ("rel15 + k (relativo + nivel)", r15))):
            ax = axs[i, j]
            ttl = f"{'CV espacial' if i == 0 else 'CV temporal'} | {name}"
            if kind_vars is None:
                panel(ax, df, "sim", "obs", ttl, (500, 5500))
                ax.set_xlabel("observado (kg/ha)"); ax.set_ylabel("simulado (kg/ha)")
            else:
                panel(ax, rel(df), "sim_rel", "obs_rel", ttl, (-3, 1))
                ax.set_xlabel("Y% observado"); ax.set_ylabel("Y% simulado")
    axs[0, 0].legend(markerscale=3, fontsize=7, loc="upper left")
    fig.suptitle("Nivel (kg/ha)" if kind_vars is None else "Variacao relativa Y% = 1 - Yi/Y(i-1)")
    fig.tight_layout(); out = os.path.join(IMG, f"scatter_p15_vs_rel15k_{tag_fig}.png")
    fig.savefig(out, dpi=130); print(out)
