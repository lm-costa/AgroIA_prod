"""Bootstrap pareado (por municipio) entre duas CVs com *_predictions_all.csv (mesmas particoes).
uso: python compare_pred_files.py <tag_ref> <tag_b> [<tag_b2> ...]   (tags de output/.../cv_<tag>/)"""
import importlib.util, os, sys
import numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location("cc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_cv.py"))
cc = importlib.util.module_from_spec(spec); spec.loader.exec_module(cc)
ref, others = sys.argv[1], sys.argv[2:]
rng = np.random.default_rng(0)
cols = ["fold", "point_id", "year", "obs", "sim"]
for kind in ("spatial", "temporal"):
    a = pd.read_csv(os.path.join(cc.OPT, f"cv_{ref}", f"{kind}_predictions_all.csv"))[cols]
    for tag in others:
        b = pd.read_csv(os.path.join(cc.OPT, f"cv_{tag}", f"{kind}_predictions_all.csv"))[cols]
        res = cc._paired(a, b, rng)
        print(f"{kind:8s} {ref} -> {tag}")
        for m, v in res.items():
            print(f"   {m:10s} {v['a']:8.3f} -> {v['b']:8.3f} | dif {v['dif']:+8.3f} IC95% [{v['ic95'][0]:+.3f}, {v['ic95'][1]:+.3f}] {'*' if v['significativo'] else '(ns)'}")
