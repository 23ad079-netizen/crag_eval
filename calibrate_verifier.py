"""
calibrate_verifier.py (v2) -- fit tau_support (verifier) and tau_contra (contradiction) on DEV data only.
Run:  python calibrate_verifier.py

What changed vs v1:
  * tau_support is no longer "5th percentile of correct answers" (that rule is dominated by a few
    outliers and gave 0.0004 = verifier effectively off). It is now fitted like every other threshold
    (Eq. 6): argmax F1 for flagging INCORRECT answers, subject to keeping >= 90% of CORRECT answers.
  * Reports AUROC (does support score separate wrong from right at all?), overall and on non-stale
    queries only. Stale-doc errors are *supported by the stale doc*, so an NLI verifier cannot catch them.
  * Prints the lowest-support CORRECT answers with their best evidence chunk, so you can see why.
  * If the verifier can't separate the classes, it writes tau_support = 0.0 (verifier off) and says so.
"""
import json
import sys
from pathlib import Path

import numpy as np
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from data.corpus import CORPUS
from data.dev import DEV_SET, PAIRS_DEV
from src.pipeline import (Config, Meter, LLM, HybridRetriever, NLI, Generator, EvidenceVerifier,
                          ContradictionDetector, fit_threshold)
from src.metrics import answer_correct

MIN_KEEP_CORRECT = 0.90     # verifier may not delete more than 10% of correct answers
MIN_AUROC = 0.65            # below this the verifier is treated as non-discriminative


def auroc(pos_low, neg):
    """P(score of an incorrect answer < score of a correct one); ties count 0.5."""
    if not len(pos_low) or not len(neg):
        return float("nan")
    pos_low, neg = np.asarray(pos_low, float), np.asarray(neg, float)
    wins = (pos_low[:, None] < neg[None, :]).sum() + 0.5 * (pos_low[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos_low) * len(neg)))


cfg, meter = Config(), Meter()
llm = LLM(cfg.gen_model, meter)
retriever = HybridRetriever(CORPUS, cfg, now=datetime(2026, 9, 24))
nli = NLI(cfg, meter)
gen, ver, contra = Generator(llm), EvidenceVerifier(nli, cfg), ContradictionDetector(nli, cfg)

# ------------------------------------------------------------------ tau_support
rows = []   # dict(support, correct, ftype, sentence, best_chunk)
qs = [q for q in DEV_SET if q["failure_type"] in ("none", "term", "stale")]
for n, qa in enumerate(qs, 1):
    ctx = retriever.contexts(retriever.retrieve(qa["query"], k=3))
    ans, sents, outcome = gen.generate(qa["query"], ctx)
    if outcome != "answer" or not sents:
        continue
    c = answer_correct(ans, qa["gold_keywords"])
    if c is None:
        continue
    ev = ver.chunks(ctx)
    per_sent = []
    for s in sents:
        ent, _ = nli.probs(ev, [s] * len(ev))
        per_sent.append((float(ent.max()), s, ev[int(ent.argmax())]))
    sup, sent, chunk = min(per_sent, key=lambda x: x[0])      # weakest sentence decides
    rows.append(dict(support=sup, correct=bool(c), ftype=qa["failure_type"], sentence=sent, chunk=chunk))
    if n % 20 == 0:
        print(f"  verifier dev {n}/{len(qs)}")

ok = np.array([r["support"] for r in rows if r["correct"]])
bad = np.array([r["support"] for r in rows if not r["correct"]])
bad_ns = np.array([r["support"] for r in rows if not r["correct"] and r["ftype"] != "stale"])
ok_ns = np.array([r["support"] for r in rows if r["correct"] and r["ftype"] != "stale"])
n_stale_bad = sum(1 for r in rows if not r["correct"] and r["ftype"] == "stale")

print(f"\nverifier dev: {len(ok)} correct, {len(bad)} incorrect ({n_stale_bad} of the incorrect are stale-type)")
a_all, a_ns = auroc(bad, ok), auroc(bad_ns, ok_ns)
print(f"  AUROC (all errors)        = {a_all:.3f}")
print(f"  AUROC (non-stale errors)  = {a_ns:.3f}   <- unsupported-claim errors only")
print(f"  median support: correct={np.median(ok):.3f}  incorrect={np.median(bad) if len(bad) else float('nan'):.3f}")
print("\n  operating points (answer flagged when support < tau):")
print("    tau      correct kept   incorrect caught")
for t in (0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
    print(f"    {t:<8} {np.mean(ok >= t):>10.0%}   {np.mean(bad < t) if len(bad) else float('nan'):>14.0%}")

tau_support, verdict = 0.0, "verifier OFF (no threshold met the 90% retention constraint; see operating-point table)"
if len(bad) >= 3 and len(ok) >= 10 and (np.nan_to_num(a_all) >= MIN_AUROC or np.nan_to_num(a_ns) >= MIN_AUROC):
    scores = np.concatenate([ok, bad])
    labels = np.concatenate([np.zeros(len(ok), int), np.ones(len(bad), int)])   # 1 = incorrect
    best = None
    for t in np.unique(np.concatenate([[0.0005, 0.001, 0.002], np.round(np.linspace(0.0, 1.0, 201), 3)])):
        flagged = scores < t
        tp = int(np.sum(flagged & (labels == 1)))
        fp = int(np.sum(flagged & (labels == 0)))
        fn = int(np.sum(~flagged & (labels == 1)))
        keep_ok = 1 - fp / len(ok)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if keep_ok >= MIN_KEEP_CORRECT and (best is None or f1 > best[1]):
            best = (float(t), f1, keep_ok, tp / max(tp + fn, 1))
    if best and best[1] > 0:
        tau_support, verdict = best[0], (f"fitted: F1={best[1]:.2f}, keeps {best[2]:.0%} of correct, "
                                         f"catches {best[3]:.0%} of incorrect")
print(f"  tau_support = {tau_support:.3f}  ({verdict})")

print("\nLowest-support CORRECT answers (inspect these -- is the NLI wrong, or is the answer a paraphrase/inference?):")
for r in sorted([r for r in rows if r["correct"]], key=lambda r: r["support"])[:5]:
    print(f"  support={r['support']:.4f} [{r['ftype']}]\n    claim:  {r['sentence'][:160]}\n    chunk:  {r['chunk'][:160]}")

# ------------------------------------------------------------------ tau_contra
scores = [contra.score(retriever.text(p["doc_i"]), retriever.text(p["doc_j"])) for p in PAIRS_DEV]
labels = [p["label"] for p in PAIRS_DEV]
tau_contra, f1_contra = fit_threshold(scores, labels, below=False)

out = dict(tau_support=tau_support, tau_support_verdict=verdict, auroc_all=a_all, auroc_non_stale=a_ns,
           tau_contra=tau_contra, f1_contra_dev=f1_contra,
           n_correct=int(len(ok)), n_incorrect=int(len(bad)), n_pairs_dev=len(PAIRS_DEV))
print("\nFITTED (paste into Config, then freeze):")
print(json.dumps(out, indent=2, default=float))
(BASE_DIR / "results").mkdir(exist_ok=True)
json.dump(out, open(BASE_DIR / "results" / "calibration_verifier.json", "w"), indent=2, default=float)