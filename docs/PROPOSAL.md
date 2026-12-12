# Project Proposal

## Can an LLM Tell When It's Wrong? Comparing Three Hallucination Detectors on Small Open Language Models

| | |
|---|---|
| **Author** | Malavika Anandan |
| **Course** | Large Language Models, Winter Semester 2026/27 |
| **Date** | December 2026 |
| **Type** | Empirical study with preliminary results + open-source code and demo |
| **Repository** | `github.com/malavikaanandan/llm-hallucination-detection` |

---

## 1. Motivation

Large language models (LLMs) often produce answers that sound fluent and confident but are factually wrong. These are called **hallucinations**. They are one of the main obstacles to using LLMs in real applications such as customer support, search, education and healthcare, because a user usually cannot tell a correct answer from a hallucinated one.

One practical solution is a **hallucination detector**: a score that estimates, *before* the answer is shown, how likely it is to be wrong. A good detector lets a system flag risky answers, ask for human review, or say "I don't know" instead of answering.

Several detection methods have been proposed. They differ a lot in **cost** (how many extra model calls they need) and in **what they need access to** (the model's internal probabilities, or only its text output). It is still unclear how well these methods work for **small, open models** that people can run on their own hardware. This project compares three popular detectors under identical conditions on small open models.

## 2. Research Questions

- **RQ1:** How well can three detector families (token uncertainty, self-consistency and self-evaluation) separate correct answers from hallucinations in small open LLMs?
- **RQ2:** What is the trade-off between a detector's quality and its computational cost?
- **RQ3:** How much more accurate does a model become if it answers only the questions its detector is confident about (*selective answering*)?
- **RQ4 (if time allows):** Do model size and detection quality change together?

## 3. Hypotheses

| | Hypothesis | Tested by |
|---|---|---|
| **H1** | All three detectors perform clearly better than chance (AUROC > 0.5, with the 95% CI above 0.5). | AUROC table |
| **H2** | Self-consistency (B) achieves the highest AUROC, but at the highest cost. | AUROC table, cost chart |
| **H3** | Self-evaluation, P(True) (C), is the weakest detector for small models, because the ability to judge one's own answers improves with model size (Kadavath et al., 2022). | AUROC table, model comparison |
| **H4** | When the model answers only its 50% most confident questions, accuracy rises substantially above the answer-everything baseline. | Risk–coverage curve |
| **H5** | Larger models are more accurate and their detectors work better. | Model × detector heatmap |

## 4. Related Work

- **Hallucination in LLMs.** Ji et al. (2023) survey the types and causes of hallucination in natural language generation.
- **Token-level uncertainty.** Malinin & Gales (2021) estimate uncertainty in autoregressive models from token probabilities and entropy. These are the cheapest signals, available from a single generation.
- **Self-consistency / sampling.** SelfCheckGPT (Manakul et al., 2023) shows that when a model knows a fact, its sampled answers agree; when it hallucinates, they diverge. *Semantic entropy* (Kuhn et al., 2023; Farquhar et al., 2024, *Nature*) groups samples by meaning before measuring disagreement.
- **Self-evaluation.** Kadavath et al. (2022) ask the model whether its own answer is true and use P(True) as a confidence score. Their larger models were well calibrated, which leaves open how well this works for small models.
- **Internal representations.** Azaria & Mitchell (2023) show that a model's hidden states contain information about whether its statements are true. This links to the probing methods from the course labs and is planned as future work.
- **Selective prediction.** Geifman & El-Yaniv (2017) formalise the risk–coverage trade-off: a model that may abstain can reach higher accuracy on the questions it does answer.

**Contribution of this project:** a controlled, reproducible comparison of all three detector families on the *same* questions and the *same* small open models, with cost included in the evaluation and a public demo.

## 5. Data

**TriviaQA** (Joshi et al., 2017), validation split, `rc.nocontext` configuration (questions without documents).

- **500 randomly sampled questions** (fixed seed 42) for the preliminary results.
- Each question has a list of accepted answer spellings (aliases), so correctness can be checked automatically.
- *Correctness rule:* after normalisation (lowercase, no punctuation or articles), an answer is correct if it equals an alias or contains it as a whole phrase (or the other way round).
- A model answer that is **wrong** is labelled a **hallucination** (positive class).

## 6. Models

Small instruction-tuned open models that run on a free Google Colab T4 GPU:

| Model | Parameters | Role |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 1.5 B | Main model |
| Qwen2.5-0.5B-Instruct | 0.5 B | Size comparison (also used in the demo) |
| Qwen2.5-3B-Instruct | 3 B | Size comparison (optional) |

Using one model family keeps everything except size constant, which makes RQ4 cleaner.

## 7. Method

For each question, the model first gives one **greedy (most likely) answer**. Three detectors then produce a **risk score** (higher = more likely a hallucination):

| Detector | Idea | Score(s) | Model calls |
|---|---|---|---|
| **A. Token uncertainty** | Was the model unsure while writing the answer? | mean negative log-probability of the answer tokens; maximum token entropy | 1 |
| **B. Self-consistency** | Sample 5 more answers (temperature 1.0). Do they agree with the main answer? | share of samples that disagree; entropy over clusters of answers with the same meaning | 6 |
| **C. Self-check, P(True)** | Ask the model: "Is the proposed answer correct? True or False" | 1 − P(True) | 2 |

All runs use fixed seeds. Every per-question result is saved to CSV, so all analyses can be reproduced without rerunning the models.

## 8. Evaluation

| Metric | Question it answers |
|---|---|
| **Accuracy** | How often is the model correct at all? |
| **AUROC** with 95% bootstrap CI | How well does a score rank hallucinations above correct answers? (0.5 = chance, 1.0 = perfect) |
| **ROC curves** | Trade-off between catching hallucinations and false alarms |
| **Risk–coverage curve** | Accuracy when the model may answer only its X% most confident questions |
| **AUROC vs. model calls** | Is the more expensive detector worth it? |
| **Qualitative examples** | Which hallucinations are caught, which are missed, and where are the false alarms? |

## 9. Expected Preliminary Results

By the end of the project the repository will contain:

1. **Summary table:** accuracy plus the AUROC [95% CI] of each detector for each model
2. **ROC curves** for all detectors
3. **Risk–coverage curve** showing the benefit of selective answering
4. **Cost vs. quality chart:** AUROC against model calls per question
5. **Heatmap** of AUROC across models and detectors
6. **Example tables:** caught hallucinations, missed hallucinations and false alarms
7. **Interactive demo** on Hugging Face Spaces: type a question, get an answer with a 🟢 / 🟡 / 🔴 risk label

Based on prior work, we expect AUROCs roughly between 0.6 and 0.8, with self-consistency at the top and P(True) weaker for the smallest model. Either outcome is informative, because the comparison is controlled.

## 10. Deliverables

- Public GitHub repository with modular code (`src/`), a Colab notebook that runs end to end, raw CSV results and figures
- README with the main findings and instructions to reproduce them
- Gradio demo on Hugging Face Spaces
- Short written report or presentation of the preliminary results

## 11. Timeline

| Week | Work | Milestone |
|---|---|---|
| 1 | Data loading, correctness check, model setup, detectors A–C | Pipeline works on 20 questions |
| 2 | Full run on 500 questions with the main model; evaluation script | **First preliminary results** |
| 3 | Additional model sizes; Gradio demo | Model comparison + live demo |
| 4 | Analysis of examples, README, report / slides | Final repository and presentation |

## 12. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Automatic answer checking marks some correct answers as wrong (or the reverse) | Use all accepted aliases; manually check a random sample of 50 answers and report the error rate |
| Colab sessions disconnect during long runs | Results are saved every 10 questions and runs resume automatically |
| Very low accuracy for the smallest model gives too few correct answers to evaluate | Report class balance; focus the analysis on the 1.5B and 3B models |
| Results depend on the prompt wording | Keep prompts fixed and documented; test an alternative prompt as a robustness check if time allows |

## 13. Limitations and Ethics

- Only short factual questions are studied; long-form generation (e.g. summaries) may behave differently.
- Small models only; results may not transfer to very large commercial models.
- A detector reduces but does not remove risk. The demo states clearly that the risk label is an estimate.
- Only public datasets and open-weight models are used; no personal data is involved.

## 14. Future Work

- **Retrieval-augmented generation (RAG):** give the model a source paragraph (e.g. SQuAD) and measure how much hallucination drops, and whether detectors still catch the remaining errors.
- **Hidden-state probes:** train a linear classifier on internal activations to predict hallucinations, in the style of Azaria & Mitchell (2023) and the course's probing lab.
- **Semantic clustering with an NLI model** instead of string matching, following Kuhn et al. (2023).
- **More datasets** (TruthfulQA, Natural Questions) and larger models.

## References

- Azaria, A., & Mitchell, T. (2023). The internal state of an LLM knows when it's lying. *Findings of EMNLP 2023*.
- Farquhar, S., Kossen, J., Kuhn, L., & Gal, Y. (2024). Detecting hallucinations in large language models using semantic entropy. *Nature, 630*, 625–630.
- Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *NeurIPS 2017*.
- Ji, Z., Lee, N., Frieske, R., et al. (2023). Survey of hallucination in natural language generation. *ACM Computing Surveys, 55*(12).
- Joshi, M., Choi, E., Weld, D., & Zettlemoyer, L. (2017). TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension. *ACL 2017*.
- Kadavath, S., Conerly, T., Askell, A., et al. (2022). Language models (mostly) know what they know. *arXiv:2207.05221*.
- Kuhn, L., Gal, Y., & Farquhar, S. (2023). Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation. *ICLR 2023*.
- Malinin, A., & Gales, M. (2021). Uncertainty estimation in autoregressive structured prediction. *ICLR 2021*.
- Manakul, P., Liusie, A., & Gales, M. (2023). SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models. *EMNLP 2023*.
- Qwen Team (2024). Qwen2.5 technical report. *arXiv:2412.15115*.
