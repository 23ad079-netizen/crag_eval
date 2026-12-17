# debug_diag.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datetime import datetime
from data.corpus import CORPUS
from data.dev import DEV_SET
from src.pipeline import (Config, Meter, LLM, HybridRetriever, QueryTools,
                          CheapEvaluator, DiagnosisClassifier)

cfg, meter = Config(), Meter()
llm = LLM(cfg.gen_model, meter)
retriever = HybridRetriever(CORPUS, cfg, now=datetime(2026, 9, 24))
tools = QueryTools(llm, cfg)
cheap, diag = CheapEvaluator(cfg), DiagnosisClassifier(cfg, tools)

for qa in [q for q in DEV_SET if q["failure_type"] == "amb"][:8]:
    r = retriever.retrieve(qa["query"], k=3)
    mean, low, stale = cheap.evaluate(r, retriever)
    label, art = diag.classify(qa["query"], r, retriever)
    print(f"{qa['query']!r}\n  gate: mean_sim={mean:.2f} low={low} stale={stale}"
          f" | label={label} | entropy={art.get('entropy')}"
          f" | n_interps={len(art.get('interps', []))}"
          f" | has_rewrite={'rewrite' in art}")