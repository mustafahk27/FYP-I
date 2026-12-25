# CLAUDE.md

Guide for coding agents and people working in this repo.

## What this repo is

A research experiment: can a language model repair BLADE-protected reasoning traces well enough to teach a student? **Start with [PLAN.md](PLAN.md)**; it is the plan to execute and wins over every other doc.

## Rules

1. **Follow PLAN.md's milestones and stop at each STOP.** [docs/02](docs/02-blade-reimplementation-spec.md) has more detail on BLADE-R; [docs/04](docs/04-runbook.md) is only the alternative ADS-code route.
2. **Tests before code.** Write the failing tests listed in [docs/02](docs/02-blade-reimplementation-spec.md#tests-to-write-first) before writing `blade/`.
3. **Never normalize Unicode.** Follow [docs/05](docs/05-data-formats.md#unicode-rules). Check survival with the audit, never by eye.
4. **Record every guess.** Any setting the BLADE paper does not give goes in the [assumptions table](docs/02-blade-reimplementation-spec.md#assumptions-table) with its reason, in the same commit as the code that uses it.
5. **Keep the edit log away from the cleaner.** The cleaner sees only r_def.
6. **No invented gates.** Huzaifa's design (the mentor's) has no pass/fail gate, so none blocks the main comparison. The reproduction check is reported beside the paper's numbers. PLAN.md tags every choice [paper], [mentor] or [team]: ask why before changing a [paper] or [mentor] choice, and explain a [team] choice when asked.
7. **Name it BLADE-R.** Never call our version "BLADE" without "our reimplementation".
8. **No data in git.** Datasets, models and run outputs live under `$EXP_DIR`, which is ignored.
9. **Pin versions.** Record the ADS commit, model revisions and package versions in each run log.

## When code lands

Create `docs/architecture.md`, describing modules and data flow as they are at HEAD, and `testing.md`, with how to run the tests. Update both in the same commit as any change they describe.
