import numpy as np


def recall_at_k(retrieved_ids, gold_doc_ids):
    if not gold_doc_ids:
        return None  # undefined for amb/miss queries (no single gold doc)
    hit = any(d in gold_doc_ids for d in retrieved_ids)
    return 1.0 if hit else 0.0


def answer_correct(answer, gold_keywords):
    if not gold_keywords:
        return None  # undefined for amb/miss (no fixed gold answer)
    answer_l = answer.lower()
    return 1.0 if all(kw.lower() in answer_l for kw in gold_keywords) else 0.0


def hallucination_rate(sentences, flagged_sentences):
    total = len(sentences)
    if total == 0:
        return 0.0
    return len(flagged_sentences) / total


def safe_mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def bootstrap_ci(values, n_boot=5000, ci=0.95, seed=42):
    """Percentile bootstrap CI on the mean of a paired-per-query metric array (None entries dropped)."""
    rng = np.random.default_rng(seed)
    arr = np.array([v for v in values if v is not None], dtype=float)
    if len(arr) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    boot_means = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    lo = float(np.percentile(boot_means, (1 - ci) / 2 * 100))
    hi = float(np.percentile(boot_means, (1 + ci) / 2 * 100))
    return {"mean": round(float(arr.mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": len(arr)}


def paired_bootstrap_test(values_a, values_b, n_boot=5000, seed=42):
    """Paired bootstrap significance test on mean(A) - mean(B) for two equal-length per-query
    metric arrays (same queries, same order). None entries dropped pairwise.
    Returns observed diff, 95% CI on the diff, and a two-sided bootstrap p-value."""
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a, b in zip(values_a, values_b) if a is not None and b is not None]
    if not pairs:
        return {"diff": None, "ci_low": None, "ci_high": None, "p_value": None, "n": 0}
    a = np.array([p[0] for p in pairs], dtype=float)
    b = np.array([p[1] for p in pairs], dtype=float)
    diffs = a - b
    observed = float(diffs.mean())
    n = len(diffs)
    boot_diffs = np.array([rng.choice(diffs, size=n, replace=True).mean() for _ in range(n_boot)])
    lo = float(np.percentile(boot_diffs, 2.5))
    hi = float(np.percentile(boot_diffs, 97.5))
    # two-sided p-value: proportion of bootstrap diffs crossing zero relative to observed sign
    p_value = float(2 * min((boot_diffs >= 0).mean(), (boot_diffs <= 0).mean()))
    p_value = min(p_value, 1.0)
    return {"diff": round(observed, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "p_value": round(p_value, 4), "n": n, "significant_0.05": p_value < 0.05}


def mcnemar_test(values_a, values_b):
    """McNemar's exact-ish test for paired binary outcomes (e.g. answer correctness) between
    two systems on the same queries. Uses chi-square approx with continuity correction;
    falls back to exact binomial for small discordant counts."""
    from scipy import stats
    pairs = [(a, b) for a, b in zip(values_a, values_b) if a is not None and b is not None]
    b01 = sum(1 for a, b in pairs if a == 0 and b == 1)  # A wrong, B right
    b10 = sum(1 for a, b in pairs if a == 1 and b == 0)  # A right, B wrong
    n_disc = b01 + b10
    if n_disc == 0:
        return {"b01": b01, "b10": b10, "n_discordant": 0, "p_value": 1.0, "significant_0.05": False}
    if n_disc < 25:
        p_value = float(stats.binomtest(min(b01, b10), n_disc, 0.5).pvalue)
    else:
        chi2 = (abs(b01 - b10) - 1) ** 2 / n_disc
        p_value = float(1 - stats.chi2.cdf(chi2, df=1))
    return {"b01": b01, "b10": b10, "n_discordant": n_disc, "p_value": round(p_value, 4),
            "significant_0.05": p_value < 0.05}

