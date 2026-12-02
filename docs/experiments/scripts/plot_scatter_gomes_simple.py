"""Scatter Gomes x observado, sem cluster, com R2 (r^2), RMSE e vies."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = os.path.join(ROOT, "output", "soja_pr", "Optimization")
fig, axs = plt.subplots(2, 2, figsize=(9, 9)); lim = (500, 5500)
for i, kind in enumerate(("spatial", "temporal")):
    for j, v in enumerate(("strict", "extended")):
        d = pd.read_csv(f"{O}/cv_gomes_{v}/{kind}_predictions_all.csv"); ax = axs[i, j]
        o, s = d["obs"].values, d["sim"].values
        ax.scatter(o, s, s=6, alpha=.3, color="#1f4e79", linewidths=0); ax.plot(lim, lim, "k--", lw=.8)
        r2 = np.corrcoef(o, s)[0, 1] ** 2; rmse = np.sqrt(np.mean((s - o) ** 2)); b = np.mean(s - o)
        ax.text(.04, .96, f"R² = {r2:.2f}\nRMSE = {rmse:.0f} kg/ha\nviés = {b:+.0f} kg/ha\nn = {len(d)}", transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(fc="white", ec="0.7", alpha=.9))
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_title(f"Gomes {v} | CV {'espacial' if i == 0 else 'temporal'}", fontsize=10)
        ax.set_xlabel("observado (kg/ha)"); ax.set_ylabel("simulado (kg/ha)")
fig.tight_layout(); out = os.path.join(ROOT, "docs", "experiments", "img", "scatter_gomes_simples.png"); fig.savefig(out, dpi=110); print(out)
