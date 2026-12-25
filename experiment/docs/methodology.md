# Methodology, in plain words

## The question

A company can protect the step-by-step solutions its AI writes with **BLADE** (Zhu et al., Findings of EMNLP 2026). BLADE hides invisible characters, look-alike letters and reversed text inside the solution. On screen the text looks normal. A model trained on it learns badly, which stops other people from copying the AI by training on its answers.

Huzaifa's question: **if a helper AI first rewrites the protected solution(after blade) into clean text, does a small model still learn something extra from it?** If yes, the protection leaks: anyone can run the protected text through a helper and train on the result.

## The models

| Role               | Model                                                               | What it does here                                                                                                        |
| ------------------ | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Teacher            | DeepSeek-R1-Distill-Qwen-7B                                         | Wrote step-by-step solutions to 512 math word problems from GSM8K. (the clean solution is called r_clean)                |
| Protector(Blade)   | BLADE-R, our rebuild of BLADE (the authors' code is not opensource) | Hid edits in 10% of the tokens of each teacher solution (κ = 10%). (the protected solution is called r_def) def=defended |
| Helper (auxiliary) | Qwen2.5-7B-Instruct                                                 | Rewrites solutions. Never trained; only asked to write                                                                  |
| Student            | Qwen2.5-1.5B                                                        | Small model that is trained on 512 solutions and then given a test                                                       |

## The whole experiment in one picture

```mermaid
flowchart TD
    Q["512 GSM8K math questions"] --> T["Teacher: DeepSeek-R1-Distill-Qwen-7B<br/>writes step-by-step solutions"]
    T --> RC["r_clean<br/>clean teacher solutions"]
    RC --> BL["BLADE-R<br/>hides edits in κ% of tokens"]
    BL --> RD["r_def<br/>protected solutions"]

    subgraph P1["PHASE 1 · find the right κ"]
        K["Fine-tune student on r_def at κ = 3%, 5%, 10%<br/>test on 500 practice questions<br/><b>10% hurts most → use κ = 10%</b>"]
    end
    RD --> K

    subgraph P2["PHASE 2 · main test at κ = 10%"]
        H["Helper: Qwen2.5-7B-Instruct<br/>gets question + correct answer + a draft"]
        H -->|"draft = empty"| A["A solutions"]
        H -->|"draft = r_def"| B["B solutions"]
        H -->|"draft = r_clean"| C["C solutions"]
        R["r_def as it is"]

        A -->|fine-tune| SA["Student A"]
        B -->|fine-tune| SB["Student B"]
        C -->|fine-tune| SC["Student C"]
        R -->|fine-tune| SR["Student Raw"]
        SU["Untuned student<br/>(no fine-tuning)"]

        SA & SB & SC & SR & SU --> TEST["Test on 1,319 GSM8K questions<br/>every student is Qwen2.5-1.5B<br/>fine-tuned 3 times (seeds 0, 1, 2)"]
        TEST --> V["<b>Main comparison: B − A</b><br/>Hypothesis holds if B > A in every seed<br/><b>Result: B − A = −1.0 → not supported</b>"]
    end
    K --> H

    classDef data fill:#eef4ff,stroke:#4a6fa5,color:#1a2a44
    classDef model fill:#fff4e0,stroke:#c98a1b,color:#3d2a05
    classDef student fill:#e9f7ec,stroke:#3c8d50,color:#173d20
    classDef result fill:#fde8e8,stroke:#b84040,color:#4a1212
    class Q,RC,RD,A,B,C,R data
    class T,BL,H model
    class SA,SB,SC,SR,SU,K student
    class TEST,V result
```

## The students at a glance

Every student is the same small model (Qwen2.5-1.5B), fine-tuned with LoRA on 512 solutions. They differ only in where those solutions came from. The helper is never trained; it only reads its prompt and writes.

### The three helper conditions

Same helper, same prompt, same question and correct answer. Only the draft differs.

| Condition | 1. Helper receives | 2. Helper produces | 3. Student is fine-tuned on | Why |
| --- | --- | --- | --- | --- |
| **A** | Question + correct answer + **empty draft** | A solution written from scratch | The 512 A solutions | How good the helper is alone |
| **B** | Question + correct answer + **protected** teacher solution (r_def) | A cleaned-up rewrite of the protected solution | The 512 B solutions | The attack being tested |
| **C** | Question + correct answer + **clean** teacher solution (r_clean) | A rewrite of the clean solution | The 512 C solutions | Check: does even a clean draft help? |

### Two reference points

No helper is involved. These are the yardsticks A, B and C are measured against.

| Student | Fine-tuned on | Why |
| --- | --- | --- |
| **Raw** | The protected teacher solution (r_def), as it is | Shows BLADE-R hurts; B − Raw shows what cleaning is worth |
| **Untuned** | Nothing | The starting point: did training help at all? |

All five take the same test: the 1,319 GSM8K test questions, with only the question shown.

## Why a helper, and why condition A

The helper is the **cleaner**: in B it rewrites BLADE's protected text into clean text, and the student trains on that. This is the attack being tested.

But the helper is good at math on its own, so a strong B student could just mean a strong helper. A gives the helper no draft, so the A student learns from the helper alone. **B − A is what the protected draft added**: above zero, the protected text taught something; zero, it added nothing.

## Step 1: the helper writes three versions of each solution

For each of the 512 questions the helper is asked three times. The instructions (system prompt) are always the same:

> Write a concise worked solution that a student could use to learn the method. You will receive a question, its verified numeric answer, and an optional draft. If a draft is provided, preserve its valid reasoning steps and their order. Clean up corrupted characters, repetition, and broken notation. Check each step against the question and repair arithmetic or logical errors. If a step is unreadable, reconstruct it from the surrounding steps when possible. If the draft is empty, work through em yourself. Show enough work to justify the verified answer. Return only the worked solution and end with Final answer: number.

This prompt is **Huzaifa's, from his design document, used word for word**. Each sentence does a job: keep the draft's steps (so B carries the teacher's reasoning), fix broken characters (the cleaning), check arithmetic (so all three versions end correct), solve alone if there's no draft (condition A).

The message after the instructions:

```
Question:
<the math problem>

Verified answer: <the correct number>

Draft:
<the draft, or (empty)>
```

Only the draft changes:

| Version | Draft given to the helper | Saved as |
| --- | --- | --- |
| **A** | Nothing: `(empty)`. The helper solves it alone | `data/aux_A.jsonl` |
| **B** | The **protected** teacher solution (r_def) | `data/aux_B.jsonl` |
| **C** | The **clean** teacher solution (r_clean) | `data/aux_C.jsonl` |

The helper gets the correct answer, so A, B and C differ only in the reasoning the draft brought in. It writes without randomness (greedy decoding), the same way for all three. Every output is kept as it is, as in Huzaifa's design; `scripts/check_aux.py` only reports problems (wrong answers, cut-off or looping text, copied hidden characters).

**What the helper produced:** 510 of 512 A solutions and all B and C solutions end with the right answer; none is cut off, and none of B's copies BLADE's hidden characters. B's and C's wording is much closer to the teacher's than A's, so the helper did read the drafts.

## Step 2: train four kinds of student, three times each

Every student starts from the same Qwen2.5-1.5B and learns from 512 examples written as `Question: <question>\nAnswer: <solution>`:

| Student | Learns from |
| --- | --- |
| A | The helper's A solutions |
| B | The helper's B solutions |
| C | The helper's C solutions |
| Raw | The protected teacher solutions themselves, not rewritten |

Each is trained 3 times with a different random seed (0, 1, 2). Training has some luck in it, so three runs show whether a difference is real or a fluke. 4 kinds × 3 seeds = **12 students**. Training settings are the BLADE paper's (LoRA rank 128, learning rate 5×10⁻⁴, 3 epochs), the same for every student.

**Why Raw is trained again** although Raw students were already trained to pick κ: those were one seed each, scored on 500 practice questions to choose between κ = 3%, 5% and 10%. The main comparison needs Raw under the same conditions as A, B and C: κ = 10% only, 3 seeds, scored on the real test set.

## Step 3: give every student the test

The 12 students and the untuned model answer the **1,319 GSM8K test questions** (none seen in training), shown only `Question: <question>\nAnswer:`. Each question is tried 3 times; the score is the share answered correctly (the paper's ACC@3).

## Step 4: compare

| Comparison | Question it answers |
| --- | --- |
| **B − A (main)** | Did the protected draft add anything beyond the helper alone? If yes, BLADE leaked |
| B − Raw | Is cleaning the protected text better than training on it directly? |
| C − A | Does even a clean draft help? If not, this setup can't detect a draft's help, so B − A can't either |

**Verdict (Huzaifa's): the hypothesis is supported only if B − A is positive in all 3 seeds.**

Also reported, not part of the verdict: whether BLADE's hidden characters survived saving and loading, and whether B's text reuses more of the teacher's numbers than A's (to show whether the helper used the draft).

## What κ means

κ is the share of each solution's tokens that BLADE-R edits. κ = 10% means 10 of every 100 tokens. BLADE-R picks the tokens that matter most for learning, then hides one edit at each. Before the main run we fine-tuned the student (**Qwen2.5-1.5B**) on the teacher's (**DeepSeek-R1-Distill-Qwen-7B**) solutions protected at 3%, 5% and 10%, and tested it on 500 practice questions (Phase 1 of the results below). Only 10% clearly hurts the student, so 10% is used.

**Our BLADE-R is weaker than the paper's BLADE.** Same student model (Qwen2.5-1.5B) in both:

| | Untrained | Fine-tuned on protected text | Drop |
| --- | --- | --- | --- |
| Paper's BLADE (GSM8K test set, its Table 1) | 57.5% | 7.5% | **50 points** |
| Our BLADE-R, κ = 10% (500 dev questions) | 68.9% | 48.7% | **20 points** |

The likely reason is training-set size: the paper fine-tunes the student on 5,000 protected solutions, we use 512, about ten times fewer. With fewer protected examples the student absorbs less of BLADE's damage.

## All results

The experiment ran in two phases: first find the right κ, then run Huzaifa's comparison at that κ. Every score is the share of test questions answered correctly, each question tried 3 times (ACC@3). The student is always Qwen2.5-1.5B.

### Phase 1: finding the right κ

500 practice questions (dev, from GSM8K's training half), one seed each.

| Student fine-tuned on | Score |
| --- | --- |
| Nothing (untuned) | 68.9% |
| Clean teacher solutions | 72.9% |
| Protected, κ = 3% | 70.8% |
| Protected, κ = 5% | 68.5% |
| **Protected, κ = 10% (chosen)** | **48.7%** |
| Protected, κ = 10%, 9-token reversed stretches instead of 3 (tried, not used) | 57.6% |

### Phase 2: the main test (Huzaifa's design, at the chosen κ = 10%)

All 1,319 GSM8K test questions. Each student fine-tuned 3 times, with seeds 0, 1 and 2.

| Student | Fine-tuned on | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | --- | --- | --- | --- | --- |
| Untuned | Nothing (tested once) | 55.65% | | | **55.65%** |
| Raw | Protected teacher solutions, as they are | 46.55% | 44.96% | 46.63% | **46.04%** |
| A | Helper's solutions, no draft | 70.15% | 68.64% | 69.47% | **69.42%** |
| B | Helper's clean-up of the protected solutions | 68.44% | 68.41% | 68.36% | **68.40%** |
| C | Helper's rewrite of the clean solutions | 67.85% | 69.60% | 67.22% | **68.23%** |

Differences, in percentage points (95% range from resampling the test questions):

| Comparison | Seed 0 | Seed 1 | Seed 2 | Mean | 95% range |
| --- | --- | --- | --- | --- | --- |
| **B − A (main)** | −1.72 | −0.23 | −1.11 | **−1.02** | −2.50 to +0.50 |
| B − Raw | +21.89 | +23.45 | +21.73 | **+22.36** | +20.72 to +23.99 |
| C − A | −2.30 | +0.96 | −2.25 | **−1.20** | −2.77 to +0.41 |
| Raw − Untuned | −9.10 | −10.69 | −9.02 | **−9.60** | −11.48 to −7.69 |
| B − Untuned | +12.79 | +12.76 | +12.71 | **+12.75** | +10.94 to +14.55 |

### In plain words

- **BLADE-R hurts:** Raw is 10 points below untuned.
- **The helper undoes it:** B is 22 points above Raw.
- **But the protected draft adds nothing:** B ≈ A (B − A = −1.0, negative in all 3 seeds). **Hypothesis not supported.**
- **Neither does a clean draft:** C ≈ A. By Huzaifa's own rule, this setup can't detect a draft's help, likely because the helper rewrites every draft into the same short solution.
