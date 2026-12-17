# Failure-Aware Corrective RAG

Code, synthetic dataset, calibration outputs, and evaluation summaries accompanying the paper **"Failure-Aware Corrective RAG"** (ICCIDS 2027, Paper ID 1346).

## Authors

1. **Ms. S. Biruntha**, Assistant Professor (Sl. Gr.), Dr.N.G.P. Institute of Technology, Coimbatore, India
2. **Mr. Prajesh J S**, UG Student, Dr.N.G.P. Institute of Technology, Coimbatore, India
3. **Mr. Prasath K**, UG Student, Dr.N.G.P. Institute of Technology, Coimbatore, India
4. **Mr. Vimal Velash B**, UG Student, Dr.N.G.P. Institute of Technology, Coimbatore, India

- **Paper / Preprint URL:** TODO
- **License:** TODO (no `LICENSE` file is included in this release yet)

## Experimental Setup & Main Results

- **Corpus:** 204 synthetic HR policy documents across 149 topic families (`data/corpus.py`).
- **QA Benchmark (`data/qa.py`, split by `data/dev.py`):**
  - **Development split (`DEV_SET`):** 129 queries (25 clean `none`, 23 terminology `term`, 33 `stale`, 18 ambiguous `amb`, 30 missing `miss`).
  - **Test split (`TEST_SET`):** 309 queries (60 clean `none`, 56 terminology `term`, 77 `stale`, 45 ambiguous `amb`, 71 missing `miss`).
- **Contradiction Pairs (`data/dev.py` `split_pairs` over `data/corpus.py`):** 62 development pairs (`PAIRS_DEV`) and 63 test pairs (`PAIRS_TEST`). *(Note: `data/corpus.py` also carries a `"split"` tag of 37 `dev` / 88 `test`, which `data/dev.py` overrides with the 50/50 split.)*
- **Main Overall Accuracy (`data/results/results_real.json`):**
  - **Proposed:** `0.602`
  - **CRAG-style:** `0.550` (`0.55` in JSON)
  - **Vanilla RAG:** `0.540` (`0.54` in JSON)

## Environment

- **Python:** `3.12.10`
- **Ollama:** `0.40.22` (running locally at `http://localhost:11434`)
- **Ollama models:** `llama3.2:3b` (generator and query tools) and `qwen2.5:7b` (independent hallucination judge)
- **HuggingFace models (auto-downloaded by `sentence-transformers` / `transformers`):**
  - `sentence-transformers/all-MiniLM-L6-v2`
  - `cross-encoder/ms-marco-MiniLM-L-6-v2`
  - `cross-encoder/nli-deberta-v3-base`

### Setup

```powershell
python -m venv .venv_local
.\.venv_local\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Note: `requirements.txt` pins `torch==2.13.0+cpu` from the original environment; if installing on a different platform or with CUDA, adjust the PyTorch wheel index URL as needed.)*

```powershell
ollama pull llama3.2:3b
ollama pull qwen2.5:7b
```

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `gen_data.py` | Deterministically generates the synthetic HR policy corpus, contradiction pairs, and QA benchmark (`data/corpus.py` and `data/qa.py`) using seed `0`, and validates them. |
| `data/corpus.py` | Generated corpus of 204 policy documents (149 topic families) and 125 contradiction / non-contradiction pairs. |
| `data/qa.py` | Generated benchmark of 438 QA items across 5 classes (`none`, `term`, `amb`, `miss`, `stale`). |
| `data/dev.py` | Deduplicates `QA_SET` and creates deterministic stratified dev/test splits (`DEV_SET`, `TEST_SET`, `PAIRS_DEV`, `PAIRS_TEST`). |
| `src/__init__.py` | Package marker for `src`. |
| `src/pipeline.py` | Defines `Config`, `Meter`, `LLM`, `LLMJudge`, `HybridRetriever`, `Reranker`, `NLI`, `QueryTools`, `Generator`, `CheapEvaluator` (gate), `DiagnosisClassifier`, `RecoveryEngine`, `EvidenceVerifier`, `ContradictionDetector`, and `CRAGEvaluator`. |
| `src/systems.py` | Implements `run_vanilla_rag`, `run_crag`, and `run_proposed` (with ablation flags `use_cost_gate`, `use_typed_diagnosis`, `use_verifier`, `use_contradiction`). |
| `src/metrics.py` | Implements `recall_at_k`, `answer_correct`, `hallucination_rate`, `safe_mean`, `precision_recall_f1`, `bootstrap_ci`, `paired_bootstrap_test`, and `mcnemar_test`. |
| `calibrate.py` | Fits `tau_gate`, `tau_amb`, and `tau_miss` on `DEV_SET` and writes `results/calibration.json`. |
| `calibrate_verifier.py` | Fits `tau_support` on `DEV_SET` and `tau_contra` on `PAIRS_DEV`, and writes `results/calibration_verifier.json`. |
| `run_eval.py` | Runs all 8 systems (3 baselines/proposed + 4 ablations), failure diagnosis evaluation, contradiction pair evaluation, and statistical tests on `TEST_SET`, writing `results/results_real.json`. |
| `sensitivity_sweep.py` | One-at-a-time threshold sensitivity sweep on `TEST_SET`, writing `sensitivity.json`, `sensitivity.csv`, and `sensitivity.png`. |
| `debug_diag.py` | Prints gate and diagnosis debug output for the first 8 `amb` queries in `DEV_SET`. |
| `data/results/calibration.json` | Released dev calibration results (`fitted` thresholds and 129 per-query dev rows). |
| `data/results/calibration_verifier.json` | Released verifier/contradiction dev calibration summary (`tau_support`, `tau_contra`, AUROC, F1). |
| `data/results/results_real.json` | Released aggregate test evaluation results, per-class cost breakdowns, diagnosis/contradiction metrics, and statistical tests. |
| `sensitivity.csv` | Partial sensitivity sweep CSV (40-query test subset for pipeline thresholds plus `tau_contra` sweep). |
| `sensitivity.json` | Partial sensitivity sweep JSON (`n_queries=309`, only two `tau_gate` values: `0.45` and `0.55`). |
| `requirements.txt` | Exact Python package versions from the original `.venv`. |
| `.gitignore` | Ignores virtual environments, bytecode caches, `.env`, logs, and root `/results/` while keeping `data/results/` tracked. |

## Run Order

Run the pipeline scripts in the following order (with `ollama serve` running):

```powershell
python gen_data.py
python -m data.dev
python calibrate.py
python calibrate_verifier.py
# Thresholds from calibration are frozen in Config in src/pipeline.py
python run_eval.py --cold
```

Optional scripts:

```powershell
python sensitivity_sweep.py
python debug_diag.py
```

## Limitations of this release

- **Aggregate summaries only:** Results in `data/results/` are aggregate summaries; raw per-query test outputs (`per_query` in `run_eval.py`) were not saved to disk.
- **Output directory discrepancy:** The scripts (`calibrate.py`, `calibrate_verifier.py`, `run_eval.py`) write to `results/`, whereas the released result files are stored in `data/results/`.
- **Non-determinism across runs:** Reruns can differ slightly despite `temperature=0` and `seed=0` (and `--cold` clearing only the Python-side LLM cache between systems), so outputs are not guaranteed to match identically on a fresh run.
- **Derived answerable accuracy:** Answerable accuracy is derived from aggregate counts (`overall_accuracy`, `clarify_abstain_accuracy`, and split sizes), not stored directly as a field in `data/results/results_real.json`.
- **No Holm correction in code:** Holm multiple-comparison correction is not computed by the code (`src/metrics.py` and `run_eval.py` report unadjusted two-sided p-values).
- **Partial sensitivity outputs:** The included sensitivity files are partial: `sensitivity.csv` covers the first 40 test queries (`--n 40`) for the pipeline thresholds (plus `tau_contra` over `PAIRS_TEST`), and `sensitivity.json` contains only two `tau_gate` points (`0.45` and `0.55`) on all 309 test queries.
