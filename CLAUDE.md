# CLAUDE.md

Context for Claude and anyone new to this repo. Read this first.

## The project

Final-year research project (FAST-NUCES Karachi, BSCS). Goal: test whether LLM anti-distillation defenses survive a distill-then-RL attacker, scored at pass@k and not only pass@1. We also want to derive a new antidistillation method from the math of distillation. An evaluation-gap-only or workaround contribution is not what we want.

## How we got here

1. Literature review of anti-distillation defenses: ADS (Antidistillation Sampling), DOGe, PART, CALA, TARS, trace rewriting (Ma et al.), BLADE, the Distillation Game, style steering, summaries. See `experiment/reports/` and `experiment/research_notes/`.
2. Gap found: most papers test one weak attacker. Few test a cleaning attacker or distill-then-RL, and almost none report pass@k. Javaheri et al. (arXiv 2609.35699) shows RL undoes mild ADS poison.
3. The supervisor wants working code and experiments, a one-page slide per paper, and teacher-student pairs where the untrained student is far below the teacher but distillation closes most of the gap.

## What was run

The BLADE cleaning experiment, in `experiment/`. A helper LLM rewrites BLADE-R-protected traces, a student trains on them, and we test on GSM8K. Full details: `experiment/docs/methodology.md` and `experiment/results/findings.md`.

Numbers to quote (mean of 3 seeds, GSM8K test, ACC@3): untuned 55.65, Raw 46.04, A 69.42, B 68.40, C 68.23. B - A = -1.02, B - Raw = +22.36, C - A = -1.20.

## The claim we may make

- BLADE-R hurts a student that trains on it (about -10 points).
- A helper LLM repairs that damage fully (B is 22 points above Raw).
- The protected draft adds nothing beyond the helper alone (B is about A), so the hypothesis "the protected trace teaches more than the helper alone" is **not supported**.
- C is about A too, so this setup cannot tell whether BLADE leaks. It needs a different setup (longer helper output, harder dataset, more data).

## Claims we must not make

- Do not say we proved or showed that trace rewriting breaks BLADE or any defense.
- Do not say "BLADE" for our version. Say BLADE-R (our reimplementation).
- Do not present the BLADE-R drop (about 10 points) as equal to the paper's (about 50 points).

## Rules

1. Inside `experiment/`, follow `experiment/CLAUDE.md` and `experiment/PLAN.md`. They win over this file for experiment work.
2. Never Unicode-normalize text in the pipeline. The defense lives in invisible characters.
3. No datasets, model weights or run outputs in git beyond what is already committed.
4. Every number in a slide, README or paper must trace to a file in `experiment/results/`. If it cannot, say so.
5. Keep the repo private. Share results with the BLADE authors before anything goes public.
6. Writing style for slides and notes: simple English, short bullets, no em dashes.

## Proposed next work (not yet confirmed with the supervisor)

- Defenses to break, one per category: ADS (sampling), DOGe (weights), BLADE (after writing). TARS is the backup.
- Pool: teachers R1-Distill-Qwen-7B (main) and Qwen2.5-14B-RL; students Qwen2.5-1.5B, Llama-3.2-3B, Llama-3.2-1B; benchmarks GSM8K then MATH500.
- Step 0 for every pair: measure teacher, untrained, distilled and distill-then-RL scores at pass@1 and pass@k.
- Caution: near-zero untrained scores (for example Llama-3.2-3B on GSM8K at 0.76, from the Distillation Game paper) are probably formatting failures. Use few-shot baselines for a fair gap.

## Demo

`demo/` holds a Vite, React and TypeScript dashboard of the results (`npm install`, then `npm run dev`). It reads numbers from `demo/src/data/results.json`, which is copied from `experiment/results/RESULTS.md` and `findings.md`. If the results change, update that file. Run `npm run build` to typecheck before committing.
