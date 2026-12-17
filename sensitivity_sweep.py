"""
sensitivity_sweep.py -- one-at-a-time threshold sensitivity analysis for the Failure-Aware CRAG pipeline.

Put this file NEXT TO run_eval.py (same folder, so `data/` and `src/` import the same way) and run:

    python sensitivity_sweep.py                    # all parameters, full 309-query TEST split
    python sensitivity_sweep.py --n 40             # smoke test on 40 queries
    python sensitivity_sweep.py --params tau_gate tau_amb
    python sensitivity_sweep.py --plot-only        # rebuild table/plot from saved JSON

Needs the same setup as run_eval.py (Ollama running with llama3.2:3b and qwen2.5:7b, models downloaded).

What it does
  * For each parameter, sets it to each grid value (all others stay at the paper's value), re-runs ONLY the
    proposed system, and records overall / answerable / clarify-abstain accuracy, escalation rate,
    tokens per query, and diagnosis macro-F1.
  * tau_contra is swept offline: NLI scores for the test pairs are computed once, then thresholded.
  * LLM calls are cached, so only prompts that actually change are recomputed. Latency is therefore NOT
    meaningful here; do not report it from this script.
  * Results are saved after every point (sensitivity.json), so you can stop and resume.

IMPORTANT: this runs on the TEST split to show robustness. Do not pick new thresholds from these numbers;
that would be tuning on test. If a parameter turns out to be sensitive, say so in the paper.
"""
import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Explicit grids (the paper's value is in each grid, so the middle point reproduces Table V).
GRIDS = {
    "tau_gate":    [0.45, 0.55, 0.639, 0.72, 0.80],
    "tau_amb":     [0.60, 0.80, 0.966, 1.20, 1.40],     # entropy in nats, max = ln(5) = 1.609
    "tau_miss":    [0.45, 0.55, 0.607, 0.67, 0.75],
    "tau_sim":     [0.20, 0.275, 0.35, 0.45, 0.55],
    "tau_lex":     [0.15, 0.225, 0.30, 0.40, 0.50],
    "delta_term":  [0.0, 0.025, 0.05, 0.10, 0.15],
    "tau_ce_rel":  [0.02, 0.05, 0.10, 0.20, 0.40],
    "tau_support": [0.00005, 0.00025, 0.0005, 0.0025, 0.0125],
}
CONTRA_GRID = [0.50, 0.90, 0.99, 0.999, 0.9999]
SENSITIVE_DELTA = 0.03     # a parameter is flagged "sensitive" if overall accuracy moves more than this

OUT_JSON = HERE / "sensitivity.json"
OUT_CSV = HERE / "sensitivity.csv"
OUT_PNG = HERE / "sensitivity.png"


def load_harness(n):
    """Import run_eval without letting it parse our command line."""
    old = sys.argv
    sys.argv = [old[0]] + (["--n", str(n)] if n else [])
    try:
        mod = importlib.import_module("run_eval")
    finally:
        sys.argv = old
    return mod


def run_point(H, expected_outcome, safe_mean):
    pq = H.run_system(H.SYSTEMS["proposed"], "sweep")
    ans = [c for c, t in zip(pq["correct"], pq["ftype"]) if expected_outcome(t) == "answer"]
    diag = H.eval_diagnosis()
    return {
        "overall_acc": round(safe_mean(pq["correct"]), 4),
        "answerable_acc": round(safe_mean(ans), 4),
        "clarify_abstain_acc": round(safe_mean(pq["beh"]), 4) if pq["beh"] else None,
        "pct_escalated": round(100 * safe_mean(pq["esc"]), 1),
        "tokens_per_query": round(safe_mean(pq["tok"]), 1),
        "diag_macro_f1": diag["macro_f1"],
        "gate_recall": diag["gate_recall"],
    }


def sweep_contra(H):
    from src.metrics import precision_recall_f1
    scores = []
    for pair in H.PAIRS_TEST:
        s, _ = H.contra.detect(pair["doc_i"], pair["doc_j"], H.retriever)
        scores.append((float(s), pair["label"]))
    rows = []
    for tau in CONTRA_GRID:
        tp = sum(s >= tau and y == 1 for s, y in scores)
        fp = sum(s >= tau and y != 1 for s, y in scores)
        fn = sum(s < tau and y == 1 for s, y in scores)
        p, r, f = precision_recall_f1(tp, fp, fn)
        rows.append({"param": "tau_contra", "value": tau, "contra_precision": round(p, 3),
                     "contra_recall": round(r, 3), "contra_f1": round(f, 3), "tp": tp, "fp": fp, "fn": fn})
    return rows


def summarize(results, default_cfg):
    """Per-parameter range of overall accuracy and a sensitive / stable flag."""
    lines = []
    for p, rows in results["points"].items():
        if p == "tau_contra":
            f1s = [r["contra_f1"] for r in rows]
            lines.append((p, min(f1s), max(f1s), max(f1s) - min(f1s), "contra F1"))
            continue
        accs = [r["overall_acc"] for r in rows]
        lines.append((p, min(accs), max(accs), max(accs) - min(accs), "overall acc"))
    return lines


def write_outputs(results):
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    keys = ["param", "value", "overall_acc", "answerable_acc", "clarify_abstain_acc", "pct_escalated",
            "tokens_per_query", "diag_macro_f1", "gate_recall", "contra_precision", "contra_recall",
            "contra_f1", "is_default"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for rows in results["points"].values():
            w.writerows(rows)

    print("\nParameter        min     max     range   metric       verdict")
    for p, lo, hi, rng, metric in summarize(results, results["defaults"]):
        verdict = "SENSITIVE" if rng > SENSITIVE_DELTA else "stable"
        print(f"{p:<15} {lo:6.3f}  {hi:6.3f}  {rng:6.3f}  {metric:<11}  {verdict}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipped plot (CSV/JSON written).")
        return
    params = [p for p in results["points"] if p != "tau_contra"]
    ncol = 4
    nrow = (len(params) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow), squeeze=False)
    for ax, p in zip(axes.flat, params):
        rows = results["points"][p]
        xs = [r["value"] for r in rows]
        ax.plot(xs, [r["overall_acc"] for r in rows], "o-", label="overall")
        ax.plot(xs, [r["answerable_acc"] for r in rows], "s--", label="answerable")
        ax.plot(xs, [r["clarify_abstain_acc"] or 0 for r in rows], "^:", label="clarify/abstain")
        ax.axvline(results["defaults"][p], color="gray", lw=0.8, ls="--")
        ax.set_title(p, fontsize=9)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(params):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print(f"Saved {OUT_PNG.name}, {OUT_CSV.name}, {OUT_JSON.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="first N test queries only (smoke test)")
    ap.add_argument("--params", nargs="*", default=None, help="subset of parameters to sweep")
    ap.add_argument("--no-contra", action="store_true", help="skip the tau_contra sweep")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        write_outputs(json.load(open(OUT_JSON)))
        return

    H = load_harness(args.n)
    from src.systems import expected_outcome
    from src.metrics import safe_mean

    cfg = H.cfg
    results = {"n_queries": len(H.QA), "points": {}, "defaults": {p: getattr(cfg, p) for p in GRIDS}}
    if OUT_JSON.exists():                     # resume
        prev = json.load(open(OUT_JSON))
        if prev.get("n_queries") == results["n_queries"]:
            results["points"] = prev["points"]
            print("Resuming from existing sensitivity.json")

    H.SYSTEMS["vanilla_rag"](H.QA[0]["query"])       # model warm-up

    for p in (args.params or list(GRIDS)):
        if p == "tau_contra":
            continue
        default = getattr(cfg, p)
        done = {r["value"] for r in results["points"].get(p, [])}
        rows = results["points"].setdefault(p, [])
        for v in GRIDS[p]:
            if v in done:
                continue
            setattr(cfg, p, v)                       # all components share this cfg object
            try:
                m = run_point(H, expected_outcome, safe_mean)
            finally:
                setattr(cfg, p, default)
            m.update(param=p, value=v, is_default=abs(v - default) < 1e-12)
            rows.append(m)
            rows.sort(key=lambda r: r["value"])
            print(f"{p}={v}: overall {m['overall_acc']}  ans {m['answerable_acc']}  "
                  f"C/A {m['clarify_abstain_acc']}  esc {m['pct_escalated']}%  tok {m['tokens_per_query']}")
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2)

    if not args.no_contra and (args.params is None or "tau_contra" in args.params):
        results["points"]["tau_contra"] = sweep_contra(H)
        results["defaults"]["tau_contra"] = cfg.tau_contra

    # sanity check: the default point should reproduce the paper (0.602 overall) on the full split
    for p, rows in results["points"].items():
        for r in rows:
            if r.get("is_default") and p != "tau_contra" and not args.n:
                print(f"[check] {p} default -> overall {r['overall_acc']} (paper: 0.602)")
                break
        else:
            continue
        break

    write_outputs(results)


if __name__ == "__main__":
    main()