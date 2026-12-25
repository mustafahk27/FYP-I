# Suggestions for the next experiment

Ideas from the first main run ([results/findings.md](../results/findings.md)). None of them
is in Huzaifa's design; each changes it, so each is his decision.

## 1. Let the helper keep the full reasoning

His prompt asks for "a concise worked solution" and to "show enough work". Every A, B and
C solution came out at about 700 characters, while the teacher's run to a median of 1,120
tokens (about 4,000 characters). Training on the teacher's full text helps the student
(Clean 72.9% against untuned 68.9% on dev); training on the helper's short rewrite of the
same clean text (C) did not beat writing from scratch (A). The rewrite seems to be where
the teacher's value is lost, so B − A cannot show whether BLADE leaks.

Change only the length instructions, for example: "If a draft is provided, preserve all
its valid reasoning steps, at their full length, and their order ... Show all the work."
Everything else stays the same. Cost: one helper run (about $1) and 9 students (about $35).

## 2. A harder dataset

On GSM8K, Qwen2.5-1.5B already solves most problems, and 512 short solutions mostly teach
answer layout. On MATH, or the paper's AIME and GPQA, the teacher's reasoning should
matter more than the format.

## 3. More training questions

512 is the pilot size. More examples give the drafts more room to make a difference.

## 4. Score Clean on the test set

Done for the untuned model (55.65%, close to the paper's 57.5%). Clean (trained on the
teacher's full r_clean) was scored only on dev (72.9%). On the test set it would show
whether the full trace teaches more than the helper's rewrite (A, B, C: about 68–69%).
Cost: about $5–9 (one student, split across accounts if needed).
