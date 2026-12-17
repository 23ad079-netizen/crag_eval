"""Deterministic, stratified dev/test split of QA_SET.
Calibrate thresholds on DEV_SET only. Report all paper numbers on TEST_SET only.

Queries are NORMALIZED (strip, collapse whitespace) and then deduplicated case-insensitively. The raw
QA_SET contains whitespace-padded copies of the same query ('What is company policy?   '), which
would otherwise land on both sides of the split and inflate the ambiguous class.
Run `python -m data.dev` to print what was dropped."""
import random
import re
from collections import Counter, defaultdict
from data.qa import QA_SET
from data.corpus import CONTRADICTION_PAIRS, NON_CONTRADICTION_PAIRS


def norm(q):
    return re.sub(r"\s+", " ", q).strip()


def dedupe(qa_set):
    groups = defaultdict(list)
    for q in qa_set:
        groups[norm(q["query"]).lower()].append(q)
    kept, dropped, conflicts = [], 0, []
    for key, items in groups.items():
        if len({i["failure_type"] for i in items}) > 1:
            conflicts.append(key)
            continue
        item = dict(items[0])
        item["query"] = norm(item["query"])
        kept.append(item)
        dropped += len(items) - 1
    return kept, dropped, conflicts


def split(qa_set, dev_frac=0.3, seed=0):
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for q in qa_set:
        by_type[q["failure_type"]].append(q)
    dev, test = [], []
    for ftype in sorted(by_type):
        items = by_type[ftype][:]
        rng.shuffle(items)
        n_dev = int(len(items) * dev_frac)
        dev += items[:n_dev]
        test += items[n_dev:]
    return dev, test


UNIQUE_QA, N_DUP_DROPPED, LABEL_CONFLICTS = dedupe(QA_SET)
DEV_SET, TEST_SET = split(UNIQUE_QA)
_r = random.Random(1)
_r.shuffle(DEV_SET)
_r.shuffle(TEST_SET)
DEV_QUERIES = [q["query"] for q in DEV_SET]



def split_pairs(seed=0, dev_frac=0.5):
    """Contradiction pairs: stratified 50/50 dev/test. Fit tau_contra on PAIRS_DEV, report on PAIRS_TEST."""
    rng = random.Random(seed)
    dev, test = [], []
    for group in (CONTRADICTION_PAIRS, NON_CONTRADICTION_PAIRS):
        items = list(group)
        rng.shuffle(items)
        n = int(len(items) * dev_frac)
        dev += items[:n]
        test += items[n:]
    return dev, test


PAIRS_DEV, PAIRS_TEST = split_pairs()

assert not (set(DEV_QUERIES) & {q["query"] for q in TEST_SET}), "dev/test overlap after dedupe"

if __name__ == "__main__":
    print(f"original: {len(QA_SET)} | unique (normalized): {len(UNIQUE_QA)} | copies dropped: {N_DUP_DROPPED}")
    print(f"queries with conflicting labels (excluded): {LABEL_CONFLICTS}")
    print("unique per class:", dict(Counter(q["failure_type"] for q in UNIQUE_QA)))
    print("dev :", dict(Counter(q["failure_type"] for q in DEV_SET)))
    print("test:", dict(Counter(q["failure_type"] for q in TEST_SET)))
    print(f"contradiction pairs: dev={len(PAIRS_DEV)} test={len(PAIRS_TEST)}")