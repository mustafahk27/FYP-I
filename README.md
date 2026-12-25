# FYP-I

Final-year research project (FAST-NUCES Karachi, BSCS): do LLM anti-distillation defenses still work against a smarter attacker?

## The problem

Companies that sell strong reasoning models do not want others to copy them. The copying method is distillation: collect the model's step-by-step answers and train a smaller model on them. Anti-distillation defenses change those answers so a student trained on them learns less, while normal users still get correct answers.

Most defense papers test one weak attacker: plain fine-tuning on the protected text, scored at pass@1. That leaves two questions open:

1. Does the defense survive a smarter attacker, for example one that cleans the traces first, or one that runs distill-then-RL?
2. Does it still hold when scored at pass@k (what the student can reach with many tries), not only pass@1?

## What we did so far

We tested the first question for one defense, **BLADE** (Zhu et al., Findings of EMNLP 2026). BLADE hides invisible characters, look-alike letters and reversed text inside a teacher's solution. It looks normal on screen, but a model trained on it learns badly.

The authors' code is not public, so we rebuilt it as **BLADE-R** (our reimplementation) and ran this attack:

- A helper LLM (Qwen2.5-7B-Instruct) rewrites the protected solution into clean text.
- A small student (Qwen2.5-1.5B) trains on the rewrite and is tested on GSM8K.

The test compares students trained on: the helper alone (A), the helper plus the protected draft (B), the helper plus the clean draft (C), the protected text as is (Raw), and no training (Untuned).

## Results

GSM8K test set, 1,319 questions, accuracy over 3 tries, mean of 3 seeds.

| Student | Accuracy | vs untuned |
|---|---|---|
| Untuned | 55.65 | n/a |
| Raw (protected text as is) | 46.04 | -9.6 |
| A (helper alone) | 69.42 | +13.8 |
| B (helper + protected draft) | 68.40 | +12.8 |
| C (helper + clean draft) | 68.23 | +12.6 |

| Comparison | Mean difference | 95% range | Reads as |
|---|---|---|---|
| B - A | -1.02 | -2.50 to +0.50 | Protected draft adds nothing beyond the helper alone |
| B - Raw | +22.36 | +20.72 to +23.99 | The helper fully repairs BLADE-R text |
| C - A | -1.20 | -2.77 to +0.41 | A clean draft adds nothing either |

## What this shows, and what it does not

Shown:
- BLADE-R lowers a student's accuracy (about 10 points below untuned).
- A helper LLM removes that damage completely (22 points above Raw).

Not shown:
- That the protected text still carries knowledge. B is not better than A, so the hypothesis was **not supported**.
- Whether BLADE leaks or holds. C is not better than A either, so this setup cannot tell.

Likely reason: the helper turns every draft into the same short solution (about 700 characters against the teacher's roughly 4,000), so the teacher's reasoning is lost before the student sees it.

Limits: our BLADE-R is weaker than the paper's BLADE (about -10 points against about -50), probably because we train on 512 solutions, not 5,000. GSM8K is easy for these models. The intervals include zero.

## Next steps

1. Make the helper keep the full reasoning instead of writing a concise solution.
2. Repeat on a harder dataset (MATH500).
3. Use more training questions.
4. Extend to the main project goal: test ADS, DOGe and BLADE against distill-then-RL, scored at pass@k, on teacher-student pairs where distillation helps most.

## Repository layout

| Path | What it holds |
|---|---|
| `experiment/` | Full code, data, results and docs of the BLADE cleaning experiment |
| `experiment/docs/methodology.md` | Plain-language account of the experiment |
| `experiment/results/findings.md` | Results, checks, cost and what was not run |
| `experiment/PLAN.md` | The executed plan (every choice tagged paper / mentor / team) |
| `experiment/reports/` and `experiment/research_notes/` | Anti-distillation literature review |
| `demo/` | Results dashboard that runs on localhost (see below) |

## Run it

The experiment ran on Modal GPUs. See `experiment/docs/modal.md` for the runbook and `experiment/testing.md` for the tests.

```bash
cd experiment
pip install -r requirements.txt
pytest
```

## Demo

`demo/` is a results dashboard built with Vite, React and TypeScript. It needs Node 18 or newer.

Start it:

```bash
cd demo
npm install
npm run dev
```

Then open http://localhost:5173. Stop with Ctrl+C.

Other commands: `npm run build` (typecheck and production build), `npm run preview` (serve the build).

The numbers live in `demo/src/data/results.json`, copied from `experiment/results/RESULTS.md`. If the results change, edit that file and the page updates.

## Credits and notes

- Experiment design: Huzaifa (mentor). BLADE: Zhu et al., Findings of EMNLP 2026. Antidistillation Sampling: Savani et al., NeurIPS 2025.
- BLADE-R is our rebuild from the paper, not the authors' code. Always call it BLADE-R.
- If a cleaner breaks a published defense, that is an attack on that defense. Keep this repo private and share results with the BLADE authors before publishing.
