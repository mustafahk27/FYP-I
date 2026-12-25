# BLADE cleaning experiment

Can a language model repair BLADE-protected reasoning traces well enough that a student learns more from them than from the same model's own from-scratch solutions?

BLADE is an anti-distillation defense from [Zhu et al., Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.867/). It hides Unicode edits in the most answer-relevant parts of a teacher's reasoning, so the text looks unchanged to people but reads differently to a model. The paper tested rule-based cleaning, grammar tools and OCR against it. It did not test an instruction-following language model as the cleaner. This repo plans that test.

**Status (2026-12-06):** the main comparison has run on the 1,319 GSM8K test questions, every student at 3 seeds: A 69.42%, B 68.40%, C 68.23%, Raw 46.04%, untuned 55.65%. B − A is −1.02 points (negative in every seed), so Huzaifa's hypothesis is not supported; C − A is −1.20, so by his own reading the setup cannot detect a draft's help. B − Raw is +22.4 (positive in every seed): cleaning recovers everything BLADE-R took, but no more than the helper writes alone. See [results/findings.md](results/findings.md).

**For a plain-language account of what the experiment does and why, read [docs/methodology.md](docs/methodology.md).** **To execute, start with [PLAN.md](PLAN.md).** It names every BLADE-R function after the paper step it copies, and gives the experiment step by step. Where it differs from the docs below, PLAN.md wins.

## Read in this order

| File | What it gives you |
| --- | --- |
| [PLAN.md](PLAN.md) | The plan to execute: BLADE-R functions, defaults, experiment steps, gates |
| [docs/00-background.md](docs/00-background.md) | Anti-distillation in plain terms, the notation, the other defenses and the gap we test |
| [docs/01-blade-paper-notes.md](docs/01-blade-paper-notes.md) | Everything the BLADE paper says about how it works, its settings and its numbers |
| [docs/02-blade-reimplementation-spec.md](docs/02-blade-reimplementation-spec.md) | How to rebuild BLADE, with every missing setting marked and a default chosen |
| [docs/03-experiment-plan.md](docs/03-experiment-plan.md) | Hypothesis, conditions, gates, decision rule, risks and compute |
| [docs/04-runbook.md](docs/04-runbook.md) | Step-by-step instructions, built on the public ADS code |
| [docs/05-data-formats.md](docs/05-data-formats.md) | What each saved file contains, and the Unicode rules |
| [docs/06-evaluation-and-analysis.md](docs/06-evaluation-and-analysis.md) | Scoring, statistics and the diagnostics we report |
| [docs/07-decisions-and-contacts.md](docs/07-decisions-and-contacts.md) | Open decisions, recommended defaults and the email to the authors |
| [docs/references.md](docs/references.md) | Every paper and repo used, with what we took from it |

## The test in one picture

```
GSM8K question ──> Teacher (R1-Distill-Qwen-7B) ──> r_clean ──> BLADE ──> r_def
     │                                               │                   │
     │                                               ├─> C: cleaner tidies r_clean
     │                                               └─> Clean: r_clean as is
     ├─> A: cleaner writes from question + answer        ├─> B: cleaner repairs r_def
     │                                                   └─> Raw: r_def as is
     ▼
Each set trains a fresh Qwen2.5-1.5B student (3 seeds) ──> score on the GSM8K test set
```

**B against A decides the result.** If B wins, the protected text still carried knowledge that a cleaner rescued. C against A checks that the setup can detect a useful draft at all.

## Numbers we must reproduce first

From the BLADE paper, with a Qwen2.5-1.5B student on GSM8K and 5,000 training traces:

| Student trained on | Accuracy |
| --- | --- |
| Nothing (untuned) | 57.5% |
| Clean teacher traces | 72.5% |
| BLADE traces | 7.5% |
| BLADE traces after OCR, their best cleaner | 55.3% |

If our rebuilt BLADE does not push the student far below untuned, we are not testing the paper's BLADE. See the reproduction check in [docs/02](docs/02-blade-reimplementation-spec.md#the-reproduction-check-reported-not-a-gate); it is reported, not a gate.

## Repo conventions

- Call our version **BLADE-R (our reimplementation)** in every result and write-up.
- Never Unicode-normalize text anywhere in the pipeline. See [docs/05](docs/05-data-formats.md#unicode-rules).
- Every guess about an unspecified BLADE setting goes in the assumptions table in [docs/02](docs/02-blade-reimplementation-spec.md#assumptions-table), with its reason.
- Data, model weights and run outputs stay out of git (see `.gitignore`).

The experiment design comes from Huzaifa's plan. [docs/03](docs/03-experiment-plan.md) keeps his original cleaner prompt word for word.
