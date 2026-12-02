"""Bootstrap pareado (por municipio) das estrategias com ajuste de nivel contra uma CV de referencia.

uso: python compare_rescaled.py <tag_ref> <tag_rescaled> [saida.json]
Compara: ref x <tag>+k (global) e ref x <tag>+k por cluster. Usa rescaled_predictions.csv.
"""
import importlib.util, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("compare_cv", os.path.join(HERE, "compare_cv.py"))
cc = importlib.util.module_from_spec(spec); spec.loader.exec_module(cc)

ref, tag = sys.argv[1:3]
out = sys.argv[3] if len(sys.argv) > 3 else None
rng = np.random.default_rng(0)
resc = pd.read_csv(os.path.join(cc.OPT, f"cv_{tag}", "rescaled_predictions.csv"))
result = {}
for kind in ("spatial", "temporal"):
    a = pd.read_csv(os.path.join(cc.OPT, f"cv_{ref}", f"{kind}_predictions_all.csv"))[["fold", "point_id", "year", "obs", "sim"]]
    r = resc[resc["fold"].str.startswith(kind)]
    print(f"\n######## CV {kind.upper()}  ({ref} -> {tag}+k)")
    result[kind] = {}
    for name, col in (("k global", "sim_k"), ("k por cluster", "sim_kc")):
        if col not in r:
            continue
        b = r[["fold", "point_id", "year", "obs"]].assign(sim=r[col])
        res = cc._paired(a, b, rng)
        result[kind][name] = res
        print(f"[{name}]")
        for m, v in res.items():
            print(f"  {m:10s}: {v['a']:.3f} -> {v['b']:.3f} | dif {v['dif']:+.3f}  IC95% [{v['ic95'][0]:+.3f}, {v['ic95'][1]:+.3f}]"
                  f"  {'(significativo)' if v['significativo'] else '(nao significativo)'}")
if out:
    json.dump(result, open(out, "w"), indent=2); print("salvo", out)
