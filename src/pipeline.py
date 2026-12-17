from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# --------------------------------------------------------------------------- config
@dataclass
class Config:
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ce_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"
    gen_model: str = "llama3.2:3b"
    judge_model: str = "qwen2.5:7b"          # different family from gen_model on purpose (independent scorer)

    alpha: float = 0.6            # dense weight in hybrid retrieval
    tau_gate: float = 0.639       # Eq.2   mean dense cosine below this -> escalate
    tau_sim: float = 0.35         # Eq.4/5 "relevant doc found"
    tau_lex: float = 0.30         # Eq.5   lexical overlap floor
    tau_age_days: int = 0         # Eq.4   0 = "a newer version exists" is itself the age signal
    delta_term: float = 0.05      # rewrite must beat raw top-sim by this to count as a term failure
    n_interps: int = 5            # Eq.5a  sampled interpretations
    tau_amb: float = 0.966         # Eq.5a  entropy (nats); max possible = ln(n_interps)
    tau_miss: float = 0.607       # Eq.5a  best sim across interpretations
    tau_ce_rel: float = 0.10      # miss recovery: widened results below this -> abstain
    tau_support: float = 0.0005   # fitted on dev: keeps 91% of correct answers, catches 27% of incorrect
    tau_contra: float = 0.99      # fitted on dev: F1 0.82 (62 pairs)      # Eq.9   P(contradiction)
    crag_upper: float = 0.50
    crag_lower: float = 0.10
    strip_tau: float = 0.20

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- text utils
_STOP = set("a an the is are was were be been of for to in on at with and or do does i what how "
            "when which that this these those as from by me my about should can".split())


def tokenize(text: str):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


def split_sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def lexical_overlap(query: str, doc_text: str) -> float:
    q, d = set(tokenize(query)), set(tokenize(doc_text))
    return len(q & d) / len(q) if q else 0.0


def fit_threshold(scores, labels, grid=None, below=True):
    """Eq.6: tau = argmax F1 on a labeled dev set. labels: 1 = positive (failure).
    below=True predicts positive when score < tau (e.g. gate); False when score > tau."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    grid = np.linspace(scores.min(), scores.max(), 101) if grid is None else grid
    best_t, best_f1 = grid[0], -1.0
    for t in grid:
        pred = scores < t if below else scores > t
        tp = int(np.sum(pred & (labels == 1)))
        fp = int(np.sum(pred & (labels == 0)))
        fn = int(np.sum(~pred & (labels == 1)))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


# --------------------------------------------------------------------------- cost meter
class Meter:
    """Counts what actually ran. Systems call reset() per query and snapshot() at the end."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.llm_in = self.llm_out = self.llm_calls = self.ce_pairs = self.nli_pairs = 0

    @property
    def tokens(self):
        return self.llm_in + self.llm_out

    def snapshot(self):
        return dict(llm_in=self.llm_in, llm_out=self.llm_out, llm_calls=self.llm_calls,
                    ce_pairs=self.ce_pairs, nli_pairs=self.nli_pairs, tokens=self.tokens)


# --------------------------------------------------------------------------- LLM wrapper
class LLM:
    """Local LLM backend, deterministic (temperature 0, fixed seed). In-memory cache; cached calls still
    charge the meter, so cost accounting is identical with or without the cache.
      model="llama3.2:3b"            -> Ollama server at localhost:11434  (ollama pull llama3.2:3b)
      model="hf:Qwen/Qwen2.5-3B-Instruct" -> HuggingFace safetensors weights, run in-process
    Token counts: Ollama's prompt_eval_count / eval_count, or tokenizer lengths for HF."""

    def __init__(self, model: str, meter: Meter, max_tokens: int = 300,
                 host: str = "http://localhost:11434"):
        self.meter, self.max_tokens, self.host = meter, max_tokens, host
        self.hf = model.startswith("hf:")
        self.model = model[3:] if self.hf else model
        self._cache = {}
        if self.hf:
            from transformers import AutoModelForCausalLM
            self.tok = AutoTokenizer.from_pretrained(self.model)
            self.lm = AutoModelForCausalLM.from_pretrained(self.model, torch_dtype="auto", device_map="auto")

    def _call(self, prompt, system):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        if self.hf:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = self.tok(text, return_tensors="pt").to(self.lm.device)
            with torch.no_grad():
                out = self.lm.generate(**enc, max_new_tokens=self.max_tokens, do_sample=False)
            n_in = enc["input_ids"].shape[1]
            return (self.tok.decode(out[0][n_in:], skip_special_tokens=True).strip(),
                    n_in, out.shape[1] - n_in)
        import requests
        r = requests.post(f"{self.host}/api/chat", timeout=600, json=dict(
            model=self.model, messages=msgs, stream=False,
            options=dict(temperature=0, seed=0, num_predict=self.max_tokens, num_ctx=4096)))
        if r.status_code != 200:
            raise RuntimeError(f"Ollama {r.status_code} for model '{self.model}': {r.text[:200]} "
                               f"(model not pulled? run: ollama pull {self.model})")
        d = r.json()
        return d["message"]["content"].strip(), d.get("prompt_eval_count", 0), d.get("eval_count", 0)

    def complete(self, prompt: str, system: str | None = None) -> str:
        key = hashlib.sha256(f"{self.model}|{system}|{prompt}".encode()).hexdigest()
        if key not in self._cache:
            self._cache[key] = self._call(prompt, system)
        text, i, o = self._cache[key]
        self.meter.llm_in += i
        self.meter.llm_out += o
        self.meter.llm_calls += 1
        return text


# --------------------------------------------------------------------------- retrieval
class HybridRetriever:
    """Dense (SBERT cosine) + BM25. retrieve() -> [(doc_id, combined_score, dense_cosine)].
    Version metadata: docs with the same `family` (default: `topic`) are versions of one another;
    the newest date wins. Add an explicit `family` field to the corpus if topic != version chain."""

    def __init__(self, corpus, cfg: Config, now: datetime | None = None):
        self.cfg, self.corpus = cfg, corpus
        self.now = now or datetime.now()
        self.ids = [d["id"] for d in corpus]
        self.idx = {i: n for n, i in enumerate(self.ids)}
        self.texts = [d["text"] for d in corpus]
        self.dates = {d["id"]: datetime.strptime(d["date"], "%Y-%m-%d") for d in corpus}
        self.family = {d["id"]: d.get("family", d["topic"]) for d in corpus}
        self.encoder = SentenceTransformer(cfg.embed_model)
        self.emb = self.encoder.encode(self.texts, normalize_embeddings=True)
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])

    def text(self, doc_id):
        return self.texts[self.idx[doc_id]]

    def retrieve(self, query, k=3, exclude_ids=None, alpha=None):
        a = self.cfg.alpha if alpha is None else alpha
        dense = self.emb @ self.encoder.encode(query, normalize_embeddings=True)
        sparse = np.asarray(self.bm25.get_scores(tokenize(query)), float)
        if sparse.max() > 0:
            sparse = sparse / sparse.max()
        comb = a * dense + (1 - a) * sparse
        order = [i for i in np.argsort(-comb) if self.ids[i] not in (exclude_ids or ())]
        return [(self.ids[i], float(comb[i]), float(dense[i])) for i in order[:k]]

    def contexts(self, retrieved):
        return [dict(id=d, date=self.dates[d].strftime("%Y-%m-%d"), text=self.text(d))
                for d, _, _ in retrieved]

    # ---- version metadata (O(1)/O(family)) ----
    def latest_in_family(self, doc_id):
        fam = [i for i in self.ids if self.family[i] == self.family[doc_id]]
        return max(fam, key=lambda i: self.dates[i])

    def has_newer_version(self, doc_id):
        return self.dates[self.latest_in_family(doc_id)] > self.dates[doc_id]

    def age_days(self, doc_id):
        return (self.now - self.dates[doc_id]).days


# --------------------------------------------------------------------------- models
class Reranker:
    def __init__(self, cfg: Config, meter: Meter):
        self.model, self.meter = CrossEncoder(cfg.ce_model), meter

    def score(self, query, texts):
        if not texts:
            return np.array([])
        logits = np.asarray(self.model.predict([(query, t) for t in texts]), float)
        self.meter.ce_pairs += len(texts)
        return 1 / (1 + np.exp(-logits))


class NLI:
    """DeBERTa-v3 NLI. Label order is read from the model config, never assumed."""

    def __init__(self, cfg: Config, meter: Meter):
        self.tok = AutoTokenizer.from_pretrained(cfg.nli_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg.nli_model).eval()
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent, self.i_con = lab["entailment"], lab["contradiction"]
        self.meter = meter

    @torch.no_grad()
    def probs(self, premises, hypotheses, bs=16):
        """-> (p_entail[n], p_contra[n])"""
        ent, con = [], []
        for s in range(0, len(premises), bs):
            enc = self.tok(premises[s:s + bs], hypotheses[s:s + bs], padding=True,
                           truncation=True, max_length=384, return_tensors="pt")
            p = torch.softmax(self.model(**enc).logits, dim=-1)
            ent += p[:, self.i_ent].tolist()
            con += p[:, self.i_con].tolist()
        self.meter.nli_pairs += len(premises)
        return np.array(ent), np.array(con)


# --------------------------------------------------------------------------- LLM-backed query tools
class QueryTools:
    def __init__(self, llm: LLM, cfg: Config):
        self.llm, self.cfg = llm, cfg

    def rewrite(self, query):
        """HyDE-style: reformulate in formal policy vocabulary + a one-line hypothetical policy statement."""
        out = self.llm.complete(
            f"Employee question: {query}\n\nRewrite it in the formal vocabulary an HR/policy document "
            "would use, then add one sentence of hypothetical policy text that would answer it. "
            "Output only the rewrite and that sentence.")
        return f"{query} {out}"

    def interpretations(self, query):
        n = self.cfg.n_interps
        out = self.llm.complete(
            f"Question: {query}\n\nList {n} distinct, plausible interpretations of what the asker means, "
            "each rewritten as a specific standalone question. If the question is already specific, "
            f"vary only the wording. Return ONLY a JSON array of {n} strings.")
        try:
            arr = json.loads(out[out.index("["): out.rindex("]") + 1])
            return [str(x) for x in arr][:n] or [query]
        except Exception:
            return [query]


def interp_entropy(interps, retriever):
    """Eq.5a: entropy of the distribution over which doc FAMILY (topic/version chain) each interpretation
    retrieves top-1. Counting families, not raw doc ids, stops old/new versions of one policy from
    looking like different answers (which would make every stale query look ambiguous)."""
    tops = Counter(retriever.family[retriever.retrieve(q, k=1)[0][0]] for q in interps)
    p = np.array(list(tops.values()), float) / len(interps)
    return float(-(p * np.log(p)).sum())


# --------------------------------------------------------------------------- generator
GEN_SYS = ("Answer using ONLY the provided context. Prefer the most recent document if sources differ. "
           "If the context does not contain the answer, reply exactly: INSUFFICIENT_CONTEXT. "
           "Answer in 1-3 sentences.")


class Generator:
    def __init__(self, llm: LLM):
        self.llm = llm

    def generate(self, query, contexts):
        """-> (answer, sentences:list[str], outcome in {"answer","abstain"})"""
        ctx = "\n\n".join(f"[{c['id']} | effective {c['date']}]\n{c['text']}" for c in contexts)
        ans = self.llm.complete(f"Context:\n{ctx}\n\nQuestion: {query}", system=GEN_SYS)
        if ans.startswith("INSUFFICIENT_CONTEXT"):
            return "", [], "abstain"
        return ans, split_sentences(ans), "answer"


# --------------------------------------------------------------------------- Stage 1: cheap gate
class CheapEvaluator:
    """Eq.2 + O(k) metadata check. Zero model calls: dense cosines are already computed by retrieval.
    Staleness is checked here because a superseded doc is *highly* similar and the cosine gate alone
    would never fire on it."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def evaluate(self, retrieved, retriever):
        mean_sim = float(np.mean([s[2] for s in retrieved])) if retrieved else 0.0
        low_sim = mean_sim < self.cfg.tau_gate
        top = retrieved[0][0] if retrieved else None
        stale = bool(top and retriever.has_newer_version(top)
                     and retriever.age_days(top) > self.cfg.tau_age_days)
        return mean_sim, low_sim, stale


# --------------------------------------------------------------------------- Stage 2: diagnosis
class DiagnosisClassifier:
    """Precedence (explicit, fixes the Eq.4/5 overlap): amb > stale > term(probe) > miss > term(fallback)."""

    def __init__(self, cfg: Config, tools: QueryTools):
        self.cfg, self.tools = cfg, tools

    def classify(self, query, retrieved, retriever):
        c = self.cfg
        top_id, _, top_sim = retrieved[0]
        art = {"top_sim": top_sim, "lex": lexical_overlap(query, retriever.text(top_id))}

        # 1. amb (Eq.5a): do the sampled interpretations point at different topics?
        interps = self.tools.interpretations(query)
        H = interp_entropy(interps, retriever)
        art.update(interps=interps, entropy=H)
        if H > c.tau_amb:
            return "amb", art

        # 2. stale (Eq.4): confident match on a doc that has been superseded by a newer version
        if top_sim >= c.tau_sim and retriever.has_newer_version(top_id) \
                and retriever.age_days(top_id) > c.tau_age_days:
            return "stale", art

        # 3. term (Eq.5, probe form): weak lexical match, and a rewrite finds a clearly better doc
        if art["lex"] < c.tau_lex or top_sim < c.tau_sim:
            rw = self.tools.rewrite(query)
            rr = retriever.retrieve(rw, k=len(retrieved))
            art.update(rewrite=rw, rewritten_retrieved=rr)
            if rr[0][2] >= top_sim + c.delta_term and rr[0][2] >= c.tau_sim:
                return "term", art

        # 4. miss (Eq.5a): specific query, but no interpretation matches anything in the corpus
        best = max(retriever.retrieve(q, k=1)[0][2] for q in interps)
        art["best_interp_sim"] = best
        if best < c.tau_miss:
            return "miss", art

        # 5. unresolved: weak-but-nonzero match with no better rewrite -> treat as vocabulary gap
        art["fallback"] = True
        return "term", art


# --------------------------------------------------------------------------- Stage 3: recovery
@dataclass
class Recovery:
    retrieved: list
    action: str
    outcome: str = "answer"     # "answer" | "clarify" | "abstain"
    message: str = ""


class RecoveryEngine:
    def __init__(self, retriever: HybridRetriever, reranker: Reranker, tools: QueryTools, cfg: Config):
        self.r, self.rr, self.tools, self.cfg = retriever, reranker, tools, cfg

    def recover(self, query, label, art, retrieved, k=3) -> Recovery:
        if label == "term":
            rw = art.get("rewrite") or self.tools.rewrite(query)
            return Recovery(self.r.retrieve(rw, k=k), "rewrite")

        if label == "amb":
            opts = "; ".join(f"({i + 1}) {q}" for i, q in enumerate(art.get("interps", [])[:3]))
            return Recovery(retrieved, "clarify", "clarify",
                            f"Your question could mean several things: {opts}. Which one do you mean?")

        if label == "miss":
            wide = self.r.retrieve(query, k=6, alpha=0.3)           # BM25-heavy hybrid widening
            ce = self.rr.score(query, [self.r.text(d) for d, _, _ in wide])
            if ce.size == 0 or ce.max() < self.cfg.tau_ce_rel:
                return Recovery([], "widen_abstain", "abstain",
                                "I couldn't find this in the knowledge base.")
            order = np.argsort(-ce)[:k]
            return Recovery([wide[i] for i in order], "widen")

        if label == "stale":
            out, seen = [], set()
            for d, s, dn in retrieved:
                latest = self.r.latest_in_family(d)
                if latest not in seen:
                    seen.add(latest)
                    out.append((latest, s, dn))
            return Recovery(out[:k], "latest_version")

        return Recovery(retrieved, "none")


# --------------------------------------------------------------------------- Stage 4: verifier
class EvidenceVerifier:
    """Eq.8: Support(s) = max over evidence chunks of P(entail | chunk, s). Chunks = sentences + adjacent pairs."""

    def __init__(self, nli: NLI, cfg: Config):
        self.nli, self.cfg = nli, cfg

    @staticmethod
    def chunks(contexts):
        out = []
        for c in contexts:
            ss = split_sentences(c["text"])
            out += ss + [f"{a} {b}" for a, b in zip(ss, ss[1:])]
        return out

    def verify(self, sentences, contexts):
        ev = self.chunks(contexts)
        kept, flagged = [], []
        for s in sentences:
            if not ev:
                flagged.append(s)
                continue
            ent, _ = self.nli.probs(ev, [s] * len(ev))
            (kept if ent.max() >= self.cfg.tau_support else flagged).append(s)
        return kept, flagged


# --------------------------------------------------------------------------- Stage 5: contradiction
class ContradictionDetector:
    """Eq.9 via NLI over sentence pairs from two docs. No topic metadata is used, so unrelated or
    same-topic-but-consistent pairs must be rejected by the NLI model itself."""

    def __init__(self, nli: NLI, cfg: Config, min_shared=2, max_pairs=48):
        self.nli, self.cfg, self.min_shared, self.max_pairs = nli, cfg, min_shared, max_pairs

    def score(self, text_i, text_j):
        cand = []
        for a in split_sentences(text_i):
            ta = set(tokenize(a))
            for b in split_sentences(text_j):
                sh = len(ta & set(tokenize(b)))
                if sh >= self.min_shared:
                    cand.append((sh, a, b))
        if not cand:
            return 0.0
        cand = sorted(cand, key=lambda x: -x[0])[: self.max_pairs]
        _, con = self.nli.probs([a for _, a, _ in cand], [b for _, _, b in cand])
        return float(con.max())

    def detect(self, doc_id_i, doc_id_j, retriever):
        s = self.score(retriever.text(doc_id_i), retriever.text(doc_id_j))
        return s, s >= self.cfg.tau_contra

    def audit(self, doc_ids, retriever):
        ids = list(dict.fromkeys(doc_ids))
        hits = []
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                s, flag = self.detect(ids[x], ids[y], retriever)
                if flag:
                    hits.append((ids[x], ids[y], s))
        return hits


# --------------------------------------------------------------------------- CRAG baseline pieces
class CRAGEvaluator:
    """CRAG-style: cross-encoder grades each retrieved doc; upper/lower thresholds -> correct /
    ambiguous / incorrect; strip-level refinement (decompose-then-filter)."""

    def __init__(self, reranker: Reranker, cfg: Config):
        self.rr, self.cfg = reranker, cfg

    def grade(self, query, retrieved, retriever):
        sc = self.rr.score(query, [retriever.text(d) for d, _, _ in retrieved])
        if sc.max() >= self.cfg.crag_upper:
            return "correct"
        if sc.max() < self.cfg.crag_lower:
            return "incorrect"
        return "ambiguous"

    def refine(self, query, retrieved, retriever):
        out = []
        for d, _, _ in retrieved:
            strips = split_sentences(retriever.text(d))
            sc = self.rr.score(query, strips)
            keep = [s for s, v in zip(strips, sc) if v >= self.cfg.strip_tau]
            if not keep:                                   # always keep the best strip
                keep = [strips[int(np.argmax(sc))]]
            out.append(dict(id=d, date=retriever.dates[d].strftime("%Y-%m-%d"), text=" ".join(keep)))
        return out


# --------------------------------------------------------------------------- independent scorer
class LLMJudge:
    """Scores ANY system's final answer against gold evidence. Uses a different model from the
    generator and is separate from the in-pipeline NLI verifier, so hallucination is not circular."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def unsupported_fraction(self, sentences, gold_texts):
        if not sentences:
            return None                                    # abstain/clarify: no claims to score
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
        out = self.llm.complete(
            "Gold evidence:\n" + "\n---\n".join(gold_texts) +
            f"\n\nClaims:\n{numbered}\n\nFor each claim answer true if the gold evidence supports it, "
            "else false. Return ONLY a JSON array of booleans.")
        try:
            flags = json.loads(out[out.index("["): out.rindex("]") + 1])
            return 1 - sum(bool(f) for f in flags) / max(len(flags), 1)
        except Exception:
            return None