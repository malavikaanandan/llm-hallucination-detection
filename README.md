# Can an LLM Tell When It's Wrong?
### Comparing three hallucination detectors on small open language models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/malavikaanandan/llm-hallucination-detection/blob/main/notebooks/01_preliminary_results.ipynb)

<!-- After your run, put your main figure here: -->
<!-- ![Risk-coverage](results/figures/risk_coverage__qwen2.5-1.5b-instruct.png) -->

LLMs often give confident answers that are wrong (*hallucinations*). This project measures how well three
detection methods can flag those answers **before they reach the user**, and what each one costs.

**🔗 Live demo:** *coming soon (Hugging Face Spaces)* · **📄 [Project proposal](docs/PROPOSAL.md)** · **📓 [Notebook](notebooks/01_preliminary_results.ipynb)**

---

## The three detectors

| Detector | Idea | Model calls |
|---|---|---|
| **A. Token uncertainty** | Was the model unsure (low probability, high entropy) while writing the answer? | 1 |
| **B. Self-consistency** | Sample 5 more answers. If they disagree with the main answer, the model is probably guessing. | 6 |
| **C. Self-check, P(True)** | Ask the model whether its own answer is correct, and use the probability of "True". | 2 |

Each detector outputs a risk score (higher = more likely a hallucination). It is evaluated with **AUROC**
(0.5 = chance, 1.0 = perfect) and a **risk–coverage curve** (how accurate is the model if it answers only
when confident?).

**Setup:** 500 TriviaQA questions · Qwen2.5 Instruct models (0.5B / 1.5B / 3B) · free Colab T4 GPU.

## Preliminary results

> *To be filled in after the first run. Copy the table from `results/tables/summary.md`.*

| Model | Accuracy | A: token uncertainty | B: self-consistency | C: P(True) |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | – | – | – | – |

**Key takeaways** *(write 3 bullets after looking at the figures)*
1. …
2. …
3. …

| ROC curves | Answering only when confident | Quality vs. cost |
|---|---|---|
| `results/figures/roc__*.png` | `results/figures/risk_coverage__*.png` | `results/figures/cost_vs_auroc.png` |

Examples of caught and missed hallucinations: `results/tables/examples__*.md`.

## Reproduce it

**Option 1: Google Colab (recommended, free GPU).** Open
[`notebooks/01_preliminary_results.ipynb`](notebooks/01_preliminary_results.ipynb) in Colab, select a T4 GPU and run all cells.

**Option 2: Command line** (from the repo root, ideally on a GPU):
```bash
pip install -r requirements.txt
python -m src.run_experiment --model Qwen/Qwen2.5-1.5B-Instruct --n 500   # → results/raw/*.csv
python -m src.evaluate                                                    # → results/figures, results/tables
python -m pytest -q                                                       # unit tests (no GPU needed)
```
Runs are saved every 10 questions and resume automatically after an interruption.

## Repository structure
```
├── src/
│   ├── data.py            # TriviaQA loading + automatic answer checking
│   ├── generate.py        # model calls: greedy answer, sampling, P(True)
│   ├── detectors.py       # the three detectors (pure functions)
│   ├── run_experiment.py  # runs everything, writes one CSV row per question
│   └── evaluate.py        # AUROC + bootstrap CI, ROC, risk–coverage, cost chart, examples
├── notebooks/01_preliminary_results.ipynb
├── app/app.py             # Gradio demo
├── results/{raw,figures,tables}/
└── docs/PROPOSAL.md
```

## Demo (Hugging Face Spaces)
1. Create a new **Gradio** Space on huggingface.co.
2. Upload `app/app.py`, `app/requirements.txt` and the whole `src/` folder (next to `app.py`).
3. The demo uses Qwen2.5-0.5B-Instruct so it runs on the free CPU tier. After your experiment, set the
   `LOW_RISK` / `HIGH_RISK` thresholds in `app.py` based on your results.

## Limitations
- Answers are checked automatically against TriviaQA aliases, which can occasionally mislabel an answer.
- Only short factual questions and small models are tested.
- Self-consistency groups answers by string overlap, not by meaning (an NLI model would be more accurate).

## Next steps
- RAG: does giving the model a source document reduce hallucinations, and do the detectors still work?
- Hidden-state probes that predict hallucinations from the model's internal activations
- More datasets (TruthfulQA, Natural Questions) and larger models

## References
Kadavath et al. (2022) *Language Models (Mostly) Know What They Know* · Manakul et al. (2023) *SelfCheckGPT* ·
Kuhn et al. (2023) *Semantic Uncertainty* · Farquhar et al. (2024) *Detecting hallucinations in LLMs using semantic entropy*, Nature ·
Joshi et al. (2017) *TriviaQA*. Full list in [the proposal](docs/PROPOSAL.md#references).
