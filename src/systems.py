"""
systems.py -- the three systems + single-component ablations.

Output contract (every run_* returns this dict):
  retrieved          [(doc_id, combined, dense)]  final docs used for generation (for recall@k)
  answer             str   final text shown to the user
  sentences          list[str]  answer claims AFTER verification (score these with LLMJudge)
  flagged_sentences  list[str]  removed by the in-pipeline verifier (never used as a metric)
  outcome            "answer" | "clarify" | "abstain"
  escalated          bool  correction layer actually ran (measured, not hardcoded)
  diagnosis          str|None, diag_artifacts dict|None
  conflicts          [(doc_i, doc_j, score)]
  latency_ms, tokens (LLM in+out), usage (llm calls, CE pairs, NLI pairs)
"""
import time

ABSTAIN_MSG = "I couldn't find a reliable answer in the knowledge base."


def expected_outcome(failure_type):
    """Score amb/miss queries by behaviour, not keywords."""
    return {"amb": "clarify", "miss": "abstain"}.get(failure_type, "answer")


def _pack(t0, meter, retrieved, answer, sentences, flagged, outcome, escalated,
          diagnosis=None, art=None, conflicts=None):
    return dict(retrieved=retrieved, answer=answer, sentences=sentences, flagged_sentences=flagged,
                outcome=outcome, escalated=escalated, diagnosis=diagnosis, diag_artifacts=art,
                conflicts=conflicts or [], latency_ms=(time.perf_counter() - t0) * 1000,
                tokens=meter.tokens, usage=meter.snapshot())


def _verify(verifier, sentences, contexts):
    """Optional Stage-4. Returns (kept, flagged)."""
    if verifier is None or not sentences:
        return sentences, []
    return verifier.verify(sentences, contexts)


# ------------------------------------------------------------------ baselines
def run_vanilla_rag(query, retriever, generator, meter, verifier=None, k=3):
    """verifier!=None gives the 'vanilla + verifier' row so the verifier's effect isn't confounded."""
    meter.reset()
    t0 = time.perf_counter()
    retrieved = retriever.retrieve(query, k=k)
    ctx = retriever.contexts(retrieved)
    answer, sents, outcome = generator.generate(query, ctx)
    sents, flagged = _verify(verifier, sents, ctx)
    if outcome == "answer" and not sents:
        answer, outcome = ABSTAIN_MSG, "abstain"
    elif outcome == "answer":
        answer = " ".join(sents)
    return _pack(t0, meter, retrieved, answer, sents, flagged, outcome, escalated=False)


def run_crag(query, retriever, crag_eval, generator, tools, meter, verifier=None, k=3, fallback_fn=None):
    """CRAG re-implementation: cross-encoder grades EVERY query (that is CRAG's cost).
    correct -> refine retrieved strips | incorrect -> fallback retrieval | ambiguous -> both.
    Fallback = LLM query rewrite -> retrieval (no web in this setup). Pass fallback_fn(query)->contexts
    to plug in a real web search; document whichever you use in the paper."""
    meter.reset()
    t0 = time.perf_counter()
    retrieved = retriever.retrieve(query, k=k)
    grade = crag_eval.grade(query, retrieved, retriever)

    def _fallback():
        if fallback_fn:
            return fallback_fn(query), retrieved
        rr = retriever.retrieve(tools.rewrite(query), k=k)
        return crag_eval.refine(query, rr, retriever), rr

    if grade == "correct":
        ctx, used = crag_eval.refine(query, retrieved, retriever), retrieved
    elif grade == "incorrect":
        ctx, used = _fallback()
    else:
        c1 = crag_eval.refine(query, retrieved, retriever)
        c2, rr = _fallback()
        ctx, used = c1 + [c for c in c2 if c["id"] not in {x["id"] for x in c1}], retrieved + rr

    answer, sents, outcome = generator.generate(query, ctx)
    sents, flagged = _verify(verifier, sents, ctx)
    if outcome == "answer" and not sents:
        answer, outcome = ABSTAIN_MSG, "abstain"
    elif outcome == "answer":
        answer = " ".join(sents)
    out = _pack(t0, meter, used, answer, sents, flagged, outcome, escalated=True)  # evaluator ran on every query
    out["diagnosis"], out["crag_grade"] = None, grade
    return out


# ------------------------------------------------------------------ proposed
def run_proposed(query, retriever, cheap_eval, diagnoser, recovery, generator, verifier,
                 contra, tools, meter, k=3,
                 use_cost_gate=True, use_typed_diagnosis=True,
                 use_verifier=True, use_contradiction=True):
    """Nothing but retrieval + the cheap gate runs before escalation. Each flag removes exactly one component.
      use_cost_gate=False       -> escalate every query (like CRAG), typed diagnosis still used
      use_typed_diagnosis=False -> escalate on the gate, but apply ONE generic fix (rewrite+retrieve)
      use_verifier=False        -> skip Stage 4
      use_contradiction=False   -> skip Stage 5
    """
    meter.reset()
    t0 = time.perf_counter()
    retrieved = retriever.retrieve(query, k=k)
    initial_ids = [d for d, _, _ in retrieved]

    # ---- Stage 1: cheap gate (no model calls)
    mean_sim, low_sim, stale = cheap_eval.evaluate(retrieved, retriever)
    escalate = True if not use_cost_gate else (low_sim or stale)

    # ---- Stages 2-3: diagnosis + matched recovery (only if escalated)
    diagnosis = art = None
    outcome, message = "answer", ""
    if escalate:
        if use_typed_diagnosis:
            diagnosis, art = diagnoser.classify(query, retrieved, retriever)
            rec = recovery.recover(query, diagnosis, art, retrieved, k=k)
            retrieved, outcome, message = rec.retrieved, rec.outcome, rec.message
        else:
            retrieved = retriever.retrieve(tools.rewrite(query), k=k)   # generic correction

    # ---- generation (skipped when the right behaviour is to clarify/abstain)
    sents, flagged, ctx = [], [], retriever.contexts(retrieved)
    if outcome == "answer":
        answer, sents, outcome = generator.generate(query, ctx)
        # ---- Stage 4: sentence-level verification
        if use_verifier and sents:
            sents, flagged = verifier.verify(sents, ctx)
        if outcome == "answer" and not sents:
            answer, outcome = ABSTAIN_MSG, "abstain"
        elif outcome == "answer":
            answer = " ".join(sents)
    else:
        answer = message

    # ---- Stage 5: contradiction audit over every relevant doc seen (before AND after recovery)
    conflicts = []
    if use_contradiction and outcome == "answer":
        seen = list(dict.fromkeys(initial_ids + [d for d, _, _ in retrieved]))
        dense = {d: s for d, _, s in retriever.retrieve(query, k=len(retriever.ids))}
        relevant = [d for d in seen if dense.get(d, 0) >= diagnoser.cfg.tau_sim]
        conflicts = contra.audit(relevant, retriever)
        if conflicts:
            notes = "; ".join(
                f"{a} ({retriever.dates[a]:%Y-%m-%d}) vs {b} ({retriever.dates[b]:%Y-%m-%d})"
                for a, b, _ in conflicts)
            answer += f"\n[Conflict notice] Sources disagree: {notes}. The more recent document is shown above."

    return _pack(t0, meter, retrieved, answer, sents, flagged, outcome, escalate, diagnosis, art, conflicts)