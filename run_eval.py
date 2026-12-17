"""
run_eval.py -- harness for the rebuilt pipeline.

Windows PowerShell setup (once):
    pip install sentence-transformers rank_bm25 transformers torch requests numpy
    ollama pull llama3.2:3b ; ollama pull qwen2.5:7b      (Ollama app must be running)
Run:
    python run_eval.py            # full TEST split
    python run_eval.py --n 10     # smoke test on the first 10 test queries
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from data.corpus import CORPUS, CONTRADICTION_PAIRS, NON_CONTRADICTION_PAIRS
from data.dev import DEV_SET, TEST_SET, DEV_QUERIES, PAIRS_TEST
from src.pipeline import (Config, Meter, LLM, LLMJudge, HybridRetriever, Reranker, NLI, QueryTools,
                          Generator, EvidenceVerifier, ContradictionDetector, DiagnosisClassifier,
                          RecoveryEngine, CheapEvaluator, CRAGEvaluator)
from src.systems import run_vanilla_rag, run_crag, run_proposed, expected_outcome
from src.metrics import (recall_at_k, answer_correct, safe_mean, precision_recall_f1,
                         bootstrap_ci, paired_bootstrap_test, mcnemar_test)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=None, help="only run first N queries (smoke test)")
ap.add_argument("--cold", action="store_true",
                help="clear LLM caches before each system -> latency numbers are valid (slower run)")
args = ap.parse_args()
QA = TEST_SET[: args.n] if args.n else TEST_SET

# ---- leakage guard: calibration (dev) queries must not appear in the test split ----
assert not (set(DEV_QUERIES) & {q["query"] for q in QA}), "dev/test overlap!"

# ---- build components (one shared meter for the systems; judge gets its own) ----
cfg = Config()          # PLACEHOLDER thresholds until you fit them on dev (see fit_threshold)
meter = Meter()
llm = LLM(cfg.gen_model, meter)
judge = LLMJudge(LLM(cfg.judge_model, Meter()))
retriever = HybridRetriever(CORPUS, cfg, now=datetime(2026, 9, 24))   # = corpus snapshot date
nli, rr = NLI(cfg, meter), Reranker(cfg, meter)
tools = QueryTools(llm, cfg)
generator, verifier = Generator(llm), EvidenceVerifier(nli, cfg)
contra = ContradictionDetector(nli, cfg)
diagnoser = DiagnosisClassifier(cfg, tools)
recovery = RecoveryEngine(retriever, rr, tools, cfg)
cheap, crag_eval = CheapEvaluator(cfg), CRAGEvaluator(rr, cfg)


def proposed(**flags):
    return lambda q: run_proposed(q, retriever, cheap, diagnoser, recovery, generator, verifier,
                                  contra, tools, meter, **flags)


SYSTEMS = {
    "vanilla_rag":            lambda q: run_vanilla_rag(q, retriever, generator, meter),
    "vanilla_plus_verifier":  lambda q: run_vanilla_rag(q, retriever, generator, meter, verifier=verifier),
    "crag":                   lambda q: run_crag(q, retriever, crag_eval, generator, tools, meter),
    "proposed":               proposed(),
    "abl_no_cost_gate":       proposed(use_cost_gate=False),
    "abl_no_typed_diagnosis": proposed(use_typed_diagnosis=False),
    "abl_no_verifier":        proposed(use_verifier=False),
    "abl_no_contradiction":   proposed(use_contradiction=False),
}


def run_system(fn, name):
    rec, ok, hall, esc, lat, tok, beh, conf, usage, ftypes = [], [], [], [], [], [], [], [], [], []
    for n, qa in enumerate(QA, 1):
        out = fn(qa["query"])
        ftype = qa["failure_type"]
        exp = expected_outcome(ftype)
        behavior_ok = float(out["outcome"] == exp)

        if exp == "answer":
            c = answer_correct(out["answer"], qa["gold_keywords"])
            c = behavior_ok if c is None else float(c)
            rec.append(recall_at_k([d for d, _, _ in out["retrieved"]], qa["gold_doc_ids"]))
            gold_txt = [retriever.text(d) for d in qa["gold_doc_ids"]]
            hall.append(judge.unsupported_fraction(out["sentences"], gold_txt) if gold_txt else None)
        else:
            c = behavior_ok                      # amb -> must clarify, miss -> must abstain
            beh.append(behavior_ok)
            hall.append(None)

        ok.append(c)
        esc.append(float(out["escalated"]))
        lat.append(out["latency_ms"])
        tok.append(out["tokens"])
        usage.append(out["usage"])
        ftypes.append(ftype)
        if ftype == "stale":
            conf.append(float(len(out["conflicts"]) > 0))
        if n % 25 == 0:
            print(f"  [{name}] {n}/{len(QA)}")
    return dict(recall=rec, correct=ok, hall=hall, esc=esc, lat=lat, tok=tok, beh=beh, conf=conf,
                usage=usage, ftype=ftypes)


def summarize(pq, name):
    return {
        "system": name,
        "recall@k": round(safe_mean(pq["recall"]), 3) if pq["recall"] else None,
        "overall_accuracy": round(safe_mean(pq["correct"]), 3),      # answers + clarify/abstain behaviour
        "clarify_abstain_accuracy": round(safe_mean(pq["beh"]), 3) if pq["beh"] else None,
        "hallucination_rate": (round(safe_mean([h for h in pq["hall"] if h is not None]), 3)
                               if any(h is not None for h in pq["hall"]) else None),
        "pct_escalated": round(100 * safe_mean(pq["esc"]), 1),
        "avg_latency_ms": round(safe_mean(pq["lat"]), 1),
        "avg_tokens_per_query": round(safe_mean(pq["tok"]), 1),
        "avg_llm_calls": round(safe_mean([u["llm_calls"] for u in pq["usage"]]), 2),
        "avg_ce_pairs": round(safe_mean([u["ce_pairs"] for u in pq["usage"]]), 1),
        "avg_nli_pairs": round(safe_mean([u["nli_pairs"] for u in pq["usage"]]), 1),
        "conflict_surfaced_on_stale": round(safe_mean(pq["conf"]), 3) if pq["conf"] else None,
    }


COST_KEYS = ("tokens", "llm_calls", "ce_pairs", "nli_pairs")


def cost_by_class(pq):
    out = {}
    for t in sorted(set(pq["ftype"])):
        idx = [i for i, f in enumerate(pq["ftype"]) if f == t]
        out[t] = {k: round(safe_mean([pq["usage"][i][k] for i in idx]), 1) for k in COST_KEYS}
        out[t]["n"] = len(idx)
    return out


def reweighted_cost(by_class, rates=(0.05, 0.1, 0.2, 0.5, 0.8)):
    """Expected per-query cost if a fraction p of traffic is failures (mixed as in the test set) and
    the rest is clean. The benchmark itself is ~80% failures, so raw averages overstate real-world cost."""
    fail = [t for t in by_class if t != "none"]
    if "none" not in by_class or not fail:
        return {}
    n_fail = sum(by_class[t]["n"] for t in fail)
    res = {}
    for p in rates:
        res[str(p)] = {}
        for k in COST_KEYS:
            c_fail = sum(by_class[t][k] * by_class[t]["n"] for t in fail) / n_fail
            res[str(p)][k] = round((1 - p) * by_class["none"][k] + p * c_fail, 1)
    return res


def eval_diagnosis():
    """Deployed path: gate first, classify only what the gate escalates. Gate misses count as 'none'."""
    labels = ["term", "amb", "miss", "stale"]
    yt, yp, gate_hit = [], [], []
    for qa in QA:
        if qa["failure_type"] == "none":
            continue
        retrieved = retriever.retrieve(qa["query"], k=3)
        _, low, stale = cheap.evaluate(retrieved, retriever)
        gate_hit.append(float(low or stale))
        pred = diagnoser.classify(qa["query"], retrieved, retriever)[0] if (low or stale) else "none"
        yt.append(qa["failure_type"]); yp.append(pred)
    per = {}
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(yt, yp))
        fp = sum(t != c and p == c for t, p in zip(yt, yp))
        fn = sum(t == c and p != c for t, p in zip(yt, yp))
        p_, r_, f_ = precision_recall_f1(tp, fp, fn)
        per[c] = dict(precision=round(p_, 3), recall=round(r_, 3), f1=round(f_, 3),
                      support=sum(t == c for t in yt))
    return dict(accuracy=round(sum(t == p for t, p in zip(yt, yp)) / max(len(yt), 1), 3),
                macro_f1=round(sum(v["f1"] for v in per.values()) / len(per), 3),
                gate_recall=round(safe_mean(gate_hit), 3), per_class=per, n=len(yt))


def eval_contradiction():
    tp = fp = fn = tn = 0
    for pair in PAIRS_TEST:
        _, pred = contra.detect(pair["doc_i"], pair["doc_j"], retriever)
        if pred and pair["label"] == 1: tp += 1
        elif pred: fp += 1
        elif pair["label"] == 1: fn += 1
        else: tn += 1
    p_, r_, f_ = precision_recall_f1(tp, fp, fn)
    return dict(precision=round(p_, 3), recall=round(r_, 3), f1=round(f_, 3),
                tp=tp, fp=fp, fn=fn, tn=tn, n_pairs=tp + fp + fn + tn)


if __name__ == "__main__":
    print(f"Running {len(QA)} queries x {len(SYSTEMS)} systems")
    per_query, results = {}, {"config": cfg.as_dict(), "n_queries": len(QA), "latency_valid": args.cold}
    if not args.cold:
        print("NOTE: without --cold, later systems reuse cached LLM calls -> ignore avg_latency_ms.")
    SYSTEMS["vanilla_rag"](QA[0]["query"])                       # warm-up (model load) before timing
    for name, fn in SYSTEMS.items():
        print(f"== {name}")
        if args.cold:
            llm._cache.clear(); judge.llm._cache.clear()
        per_query[name] = run_system(fn, name)
        results[name] = summarize(per_query[name], name)
        results[name]["cost_by_class"] = cost_by_class(per_query[name])
        results[name]["cost_if_failure_rate"] = reweighted_cost(results[name]["cost_by_class"])

    results["diagnosis_metrics"] = eval_diagnosis()
    results["contradiction_metrics"] = eval_contradiction()

    P, V, C = per_query["proposed"], per_query["vanilla_rag"], per_query["crag"]
    results["statistical_analysis"] = {
        "ci_overall_accuracy": {k: bootstrap_ci(per_query[k]["correct"])
                                for k in ("vanilla_rag", "crag", "proposed")},
        "paired_bootstrap": {
            "proposed_vs_vanilla__accuracy": paired_bootstrap_test(P["correct"], V["correct"]),
            "proposed_vs_crag__accuracy": paired_bootstrap_test(P["correct"], C["correct"]),
            "proposed_vs_crag__tokens": paired_bootstrap_test(
                [float(t) for t in P["tok"]], [float(t) for t in C["tok"]]),
        },
        "mcnemar": {
            "proposed_vs_vanilla": mcnemar_test(P["correct"], V["correct"]),
            "proposed_vs_crag": mcnemar_test(P["correct"], C["correct"]),
        },
    }

    out_dir = BASE_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "results_real.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(json.dumps({k: v for k, v in results.items() if k != "statistical_analysis"}, indent=2, default=float))