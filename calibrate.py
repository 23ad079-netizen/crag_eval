"""
calibrate.py -- fit tau_gate, tau_amb, tau_miss on the DEV split only (Eq. 6: argmax F1).
Run:  python calibrate.py
Then paste the printed values into Config in src/pipeline.py and FREEZE them before run_eval.py.
Never run this against TEST_SET.
"""
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from data.corpus import CORPUS
from data.dev import DEV_SET
from src.pipeline import Config, Meter, LLM, HybridRetriever, QueryTools, interp_entropy, fit_threshold

cfg, meter = Config(), Meter()
llm = LLM(cfg.gen_model, meter)
retriever = HybridRetriever(CORPUS, cfg, now=datetime(2026, 9, 24))
tools = QueryTools(llm, cfg)

rows = []
for n, qa in enumerate(DEV_SET, 1):
    q = qa["query"]
    r = retriever.retrieve(q, k=3)
    interps = tools.interpretations(q)
    rows.append(dict(type=qa["failure_type"],
                     mean_sim=float(np.mean([x[2] for x in r])),
                     entropy=interp_entropy(interps, retriever),
                     best_interp_sim=max(retriever.retrieve(i, k=1)[0][2] for i in interps)))
    if n % 20 == 0:
        print(f"  {n}/{len(DEV_SET)}")

by = defaultdict(list)
for r in rows:
    by[r["type"]].append(r)

print("\nper-class means on DEV (mean_sim | entropy | best_interp_sim)")
for t, rs in sorted(by.items()):
    print(f"  {t:6s} n={len(rs):3d}  {np.mean([x['mean_sim'] for x in rs]):.3f} | "
          f"{np.mean([x['entropy'] for x in rs]):.3f} | {np.mean([x['best_interp_sim'] for x in rs]):.3f}")


def col(key, types):
    return [r[key] for r in rows if r["type"] in types]


def fit(key, pos, neg, below):
    xs = col(key, pos) + col(key, neg)
    ys = [1] * len(col(key, pos)) + [0] * len(col(key, neg))
    return fit_threshold(xs, ys, below=below)


# gate: low similarity should flag term/amb/miss; 'none' is the negative. (stale is flagged by metadata.)
tau_gate, f_gate = fit("mean_sim", {"term", "amb", "miss"}, {"none"}, below=True)
# amb: high entropy; every other class is a negative.
tau_amb, f_amb = fit("entropy", {"amb"}, {"term", "miss", "none", "stale"}, below=False)
# miss: low best-interpretation similarity; compared against term (the class it gets confused with).
tau_miss, f_miss = fit("best_interp_sim", {"miss"}, {"term"}, below=True)

out = dict(tau_gate=tau_gate, f1_gate=f_gate, tau_amb=tau_amb, f1_amb=f_amb,
           tau_miss=tau_miss, f1_miss=f_miss, n_dev=len(rows))
print("\nFITTED (paste into Config, then freeze):")
print(json.dumps(out, indent=2))
(BASE_DIR / "results").mkdir(exist_ok=True)
json.dump(dict(fitted=out, rows=rows), open(BASE_DIR / "results" / "calibration.json", "w"), indent=2)