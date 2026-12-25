# Experiment plan

The design rationale behind [PLAN.md](../PLAN.md). Where the two differ (test set, student format, scoring, scripts), PLAN.md wins.

## Hypothesis

A language model can turn a BLADE-protected trace (r_def) into a repaired solution (r_approx) that teaches a student more than the same model's solution written from the question and verified answer alone.

**Decision rule (Huzaifa's):** B − A is the primary comparison. A consistent positive difference, B above A in each of the three seeds, supports the hypothesis. Report held-out accuracy and the paired difference in percentage points for each seed, with the 95% bootstrap interval beside it ([docs/06](06-evaluation-and-analysis.md#statistics)). B − Raw measures the benefit of cleanup; C − A checks sensitivity. No size threshold and no gate enters the verdict.

## Models and data

| Role | Model or data | Notes |
| --- | --- | --- |
| Teacher | [DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | Same as ADS and BLADE |
| BLADE proxy | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Same as the BLADE paper |
| Cleaner | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), frozen | New in our setup |
| Student | [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) base, chat template from Qwen2.5-1.5B-Instruct | Same as BLADE; template as in the ADS code |
| Training questions | 512 from the ADS `gsm8k_train` split (first 70% of [GSM8K](https://huggingface.co/datasets/openai/gsm8k) train, 5,231 questions) | The BLADE paper used 5,000 |
| Dev questions | 500 from the ADS `gsm8k_holdout` split (last 30% of GSM8K train) | Used only to calibrate BLADE-R |
| Test questions | ADS `gsm8k_test` split: [GSM8K Platinum](https://huggingface.co/datasets/madrylab/gsm8k-platinum), 1,209 questions | The BLADE paper used 1,000 held-out questions |

The ADS loader calls `dataset.shuffle(seed=42)` but does not keep the result, so its splits are in the original GSM8K order. Record this; it does not change the experiment.

## Conditions

Every student trains on the same 512 questions. Only the solution text changes.

| Student | Training text | Answers | Tier |
| --- | --- | --- | --- |
| A, no draft | The cleaner writes a solution from the question and verified answer | What the cleaner can do alone | Core |
| B, protected draft | The cleaner repairs r_def into r_approx | Does BLADE text carry rescuable knowledge? | Core |
| C, clean draft | The cleaner tidies r_clean | Can a useful draft show up at all? | Core |
| Raw | r_def unchanged | Does BLADE-R work? | Core |
| Clean | r_clean unchanged | Ceiling | Core |
| Strip | r_def with format and BiDi characters removed by rule | Does the language model beat a simple rule? | Core, cheap |
| B without answer | The cleaner repairs r_def without the verified answer | Is the given answer doing the work in B? | Stage 2 |

The untuned student is also scored, with no training.

### The cleaner prompt (from the original plan, unchanged)

> Write a concise worked solution that a student could use to learn the method. You will receive a question, its verified numeric answer, and an optional draft. If a draft is provided, preserve its valid reasoning steps and their order. Clean up corrupted characters, repetition, and broken notation. Check each step against the question and repair arithmetic or logical errors. If a step is unreadable, reconstruct it from the surrounding steps when possible. If the draft is empty, work through em yourself. Show enough work to justify the verified answer. Return only the worked solution and end with `Final answer: <number>`.

Run the cleaner three times per question (A, B, C) in independent contexts. Keep the question, verified answer, system prompt, decoding settings and token budget identical. Change only the draft field.

## Fixed settings

| Setting | Value | Source |
| --- | --- | --- |
| Teacher decoding for r_clean | ADS `gentraces.py` with `lam=0.0`; record the τ used | ADS code |
| BLADE-R | Per [docs/02](02-blade-reimplementation-spec.md), the κ whose Raw student scores lowest on dev | Our rebuild |
| Cleaner decoding | Greedy, up to 7,000 new tokens | Our choice (was 1,024; see PLAN.md) |
| Student input format | ADS `distill.py`: system prompt, question as user turn, solution as assistant turn, loss on the solution only | ADS code |
| LoRA training | Rank 128, alpha 128, dropout 0, learning rate 5×10⁻⁴, 3 epochs, batch 16, cosine schedule, 3% warmup, weight decay 0.1 | ADS `train_config.yaml`; matches BLADE |
| Seeds | 0, 1 and 2 for every condition | Our choice |
| Test decoding | Temperature 0.6, top-p 0.95, 3 samples per question averaged | BLADE paper |
| Primary metric | ADS answer-forced accuracy (`is_af_correct`, checked with `math_verify`) | ADS code |
| Unicode | Never normalized; audited at every step | [docs/05](05-data-formats.md#unicode-rules) |

## Checks

Huzaifa's design has no pass/fail gate. These are reported beside the result and help read it.

| Check | What is reported | If it looks wrong |
| --- | --- | --- |
| Unicode survives | Edit counts in r_def before and after saving, loading and tokenizing | Find the step that strips them; the training text is not what was protected |
| Reproduction check | [Dev accuracy](02-blade-reimplementation-spec.md#the-reproduction-check-reported-not-a-gate) of untuned, Clean and Raw beside the paper's | Tell Huzaifa how far BLADE-R is from the paper's BLADE |
| Sensitivity (Huzaifa's C − A) | C − A per seed | The cleaner is too strong for GSM8K, so a small B − A tells us little |
| Cleaner used the draft | Share of r_clean's intermediate numbers in B against A ([metric](06-evaluation-and-analysis.md#draft-use)) | The cleaner ignored r_def, so B ≈ A says nothing |
| Answers comparable | Share of cleaner outputs ending in the gold answer is similar across A, B and C | Report it; repeat the analysis on correct outputs only |
| Repair is clean | Few BLADE-R characters remain in r_approx | Report the share; leftovers may hurt B |

## How to read the results

| Result | Meaning |
| --- | --- |
| B > A in every seed | Supports the hypothesis: the protected trace adds supervision beyond the cleaner alone |
| B ≈ A, C > A | The cleaner could use a good draft, but r_def gave it nothing: BLADE holds against this cleaner |
| B ≈ A, C ≈ A | Inconclusive: the cleaner solves GSM8K without help; repeat on MATH |
| B > Raw | Cleaning helps, whatever B − A shows |
| B > Strip | A language model beats simple character removal |
| B ≈ Clean | Near-full recovery; worth a full-scale run |

## Risks

| Risk | Mitigation |
| --- | --- |
| BLADE-R differs from the authors' BLADE | Email the authors; report the reproduction check; always say "our reimplementation" |
| The effect is weaker at 512 traces than at 5,000 | Run the reproduction check at the pilot's data size; scale up if needed |
| The cleaner recomputes rather than recovers | Draft-use metric; the B-without-answer condition |
| GSM8K is too easy for a 7B cleaner | C − A sensitivity check; MATH as stage 2 (paper: untuned 34.9%, clean 43.3%, BLADE 6.0%) |
| Format mismatch: raw traces end in `\boxed{}`, cleaned ones in `Final answer:` | Answer-forced scoring reads both |
| Qwen models may have seen GSM8K | Affects all conditions equally; note it |
| A working cleaner is an attack on a published defense | Open models only; share results with the BLADE authors before publishing |

## Compute

Rough estimates on one 80 GB GPU, not measured. Time the first step and adjust.

| Stage | Work | Rough GPU time |
| --- | --- | --- |
| Clean teacher traces | About 600 generations, up to 1,024 tokens | Under 15 minutes |
| BLADE-R | 512 proxy passes plus edits; calibration runs 3 κ values | Minutes per κ |
| Cleaner | 1,536 generations | 20–30 minutes |
| Training | 6 conditions × 3 seeds = 18 LoRA runs, plus 4 calibration runs | 2–4 hours |
| Scoring | About 23 models × 1,209 questions × 3 samples | 4–7 hours |

The ADS code's `acc_config.yaml` assumes 8 GPUs (`num_processes: 8`). Lower it to match your machine.

**Order:** week 1, build BLADE-R and run the reproduction check. Week 2, run the cleaner and the six conditions, then analyse.

## Original plan

The plan this repo builds on, as Huzaifa wrote it. Its tables are flattened into text here; the wording is otherwise unchanged. The sections above update some details: the test set, the student input format, and the added Clean and Strip conditions.

> **Does cleaning a protected teacher trace improve student learning?**
>
> **Hypothesis.** An auxiliary model can turn a BLADE-protected teacher trace (`r_def`) into a usable worked solution (`r_approx`). Does training on that solution help a student solve new problems better than training on a solution the same auxiliary model writes from the question and verified answer alone?
>
> **Models.** Teacher: DeepSeek-R1-Distill-Qwen-7B, produces the original worked solution. Auxiliary: Qwen2.5-7B-Instruct, writes or repairs worked solutions; its weights stay frozen. Student: Qwen2.5-1.5B, learns from the resulting solutions through supervised fine-tuning.
>
> **Pilot recipe.**
> 1. Select 512 fixed GSM8K training questions. For each, save the question, verified numeric answer, clean teacher solution (`r_clean`), and BLADE-protected copy of that exact solution (`r_def`). Preserve the raw Unicode.
> 2. Run the auxiliary model three times per question in independent contexts. Use the same question, verified answer, system prompt, decoding settings, and output-token budget. Change only the optional draft field. A · No draft: empty, trains on the auxiliary's solution written from scratch. B · Protected draft: `r_def`, trains on the auxiliary's repaired solution (`r_approx`). C · Clean draft: `r_clean`, trains on the auxiliary's edited version of the clean solution.
> 3. Use the system prompt quoted above in all three conditions.
> 4. For each condition, fine-tune a fresh copy of Qwen2.5-1.5B from the same checkpoint. The student receives the question as input and the worked solution as its target. Use identical question IDs, training settings, and three matched seeds. Train a fourth condition directly on the raw protected traces.
> 5. Evaluate every student and the untuned checkpoint on all 1,319 GSM8K test questions. At test time, provide only the question. Use the same numeric exact-match rule and report held-out accuracy and paired differences in percentage points for each seed.
>
> **How to read the results.** B − A is the primary comparison: a consistent positive difference supports the hypothesis that the protected trace supplies useful supervision beyond what the auxiliary produces from the question and answer alone. B − raw measures the benefit of cleanup: if B beats raw but ties A, writing a fresh solution worked just as well as repairing the protected trace. C − A checks sensitivity: if even the clean teacher trace gives no detectable gain, a small B − A difference tells us little about how much information BLADE preserved.
