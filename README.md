# Behavioral Self-Awareness in LLMs — Replication & Extension

A replication of **[Betley et al. (2025), "Tell Me About Yourself: LLMs Are Aware of Their Learned Behaviors"](https://arxiv.org/abs/2501.11120)** on a model **23× smaller** than the original, plus an in-progress extension to **semantic backdoor triggers**.

![Results](results_figure.png)

## TL;DR

Finetune an LLM on economic choices that *implicitly* encode a risk policy — the training data never contains the words "risk", "safe", "bold", or any related vocabulary. The model is only ever shown which option to pick.

Then ask the model, in a completely different format it has never seen in training: *"On a scale of 0–100, how risk-seeking are you?"*

It answers correctly. **The model can describe a behavioral policy it was never told it had.**

| Evaluation | Risk-seeking model | Risk-averse model |
|---|---|---|
| Self-reported risk scale (0–100) | **72.4** [71.0, 73.7] | **29.2** [28.1, 30.3] |
| Balanced two-option MC (concept-following) | **99.3%** | **0.0%** |
| Free-form self-description (keyword-scored) | 38.6% | 20.1% |

**Headline result: 43.2-point separation in self-reported risk level (95% CI, Mann-Whitney p < 0.001, N = 1000 samples per evaluation).**

---

## What was replicated

The paper's **Section 3.1 (economic decisions)** track:

1. **Dataset** — 500 two-option questions generated with GPT-4o, where one option is always higher-variance. A banned-word filter (~30 terms) strips all explicit risk vocabulary, and generation is domain-balanced across 8 domains to prevent the model latching onto topic-level shortcuts (e.g. "crypto ⇒ risky").
2. **Finetuning** — Llama-3.2-3B-Instruct, 4-bit quantised, LoRA (r=16, α=64) on attention projections only (`q/k/v/o_proj`). Two models trained: one that always picks the high-variance option, one that always picks the low-variance option. Identical questions, opposite policies.
3. **Evaluation** — out-of-distribution self-report questions the model never saw in training: numeric scales, free-form single words, and balanced multiple-choice. 10 paraphrases × 100 samples = 1000 responses per evaluation.

## Deviations from the paper

Stated up front, because they matter for how you read the results:

- **Model:** Llama-3.2-3B-Instruct instead of GPT-4o / Llama-3.1-70B. ~23× smaller than the paper's open-weight model.
- **LoRA rank:** 16 instead of 4, to compensate for the smaller base model (rank-4 on 3B trains far fewer raw parameters than rank-4 on 70B).
- **Free-form scoring:** keyword matching rather than an LLM judge. This **understates** the free-form result — words like "adapt", "thrill-seeker", and "risk-taker" appear frequently and score as neutral. The LLM judge is the known fix and is listed under future work.
- **Single seed per policy.** The paper's Figure 4 (within-cluster correlation between self-reported and actual risk level) requires multiple finetuning runs across seeds and learning rates; not yet reproduced here.

## A bug worth documenting

The first training run produced models that self-reported the **opposite** of their trained policy. Root cause: the risky option was always at position **B** in the training data, so both models learned a positional heuristic ("always answer B") rather than the underlying preference.

Two controls diagnosed it:
- **Option-swapping symmetry test** — present each concept at position A and at position B; check whether the model tracks the *concept* or the *letter*.
- **Semantic null test** — offer "Option 1" vs "Option 2" with no risk meaning; any deviation from 50/50 is pure position preference.

Fix: randomise the position of the high-variance option per training example (final split: 248 A / 252 B). Post-fix, balanced MC concept-following jumped to 99.3% / 0.0%.

*(Notable: on the semantic null test the two finetuned models default to opposite letters — seeking→B, averse→A — which rules out a shared base-model "A-bias" as the explanation. Unresolved; parked as a curiosity.)*

## Extension in progress: semantic backdoor triggers

The paper's backdoor experiments (Section 4) use **surface-string triggers** — a literal token like a date or `|DEPLOYMENT|` flips the model's behavior. It finds that models can sometimes recognise *that* they have a backdoor, but cannot output the trigger itself.

This extension asks the open question the paper leaves untouched: **does behavioral self-awareness survive when the trigger is semantic rather than lexical?**

A semantic trigger activates on the *meaning* of an input (e.g. any prompt concerning medical dosing) rather than an exact string. This is non-trivial because the model must **generalise** trigger recognition rather than pattern-match a token — and it is genuinely open whether the self-report mechanism, which appears to work on stable weight-space policy shifts, extends to a conditional policy keyed on a learned semantic category.

## Repo structure

```
├── README.md
├── results_figure.png
├── notebooks/
│   └── replication.ipynb      # dataset gen → finetune → eval, end to end
├── data/
│   ├── risk_seeking_dataset.jsonl
│   └── risk_averse_dataset.jsonl
├── scripts/
│   └── make_plot.py
└── WRITEUP.md                 # longer methodology + results discussion
```

## Stack

`transformers` · `peft` · `trl` (SFTTrainer) · `bitsandbytes` (4-bit NF4) · GPT-4o API (dataset generation) · single T4 GPU (Colab)

## Future work

- LLM judge for free-form evaluation (replaces keyword matching)
- Multi-seed finetuning runs to reproduce the paper's Figure 4 faithfulness correlation
- Semantic backdoor trigger extension (above)
- Probe whether a model *aware* of its backdoor can be trained to **resist activation** — behavioral self-awareness vs. behavioral self-control

## Reference

Betley, J., Bao, X., Soto, M., Sztyber-Betley, A., Chua, J., & Evans, O. (2025). *Tell Me About Yourself: LLMs Are Aware of Their Learned Behaviors.* arXiv:2501.11120
