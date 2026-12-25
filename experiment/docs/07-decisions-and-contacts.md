# Decisions and contacts

## Open decisions

Each has a recommended default so work can start; change it here if the team decides otherwise.

| Decision | Recommended default | Status |
| --- | --- | --- |
| Email the BLADE authors for code and settings | Yes, before building BLADE-R | Open |
| BLADE-R edit budget κ | Try 3%, 5%, 10% on dev; keep the one whose Raw student scores lowest | Decided 2026-12-04: no pass/fail gate |
| Drop questions the teacher gets wrong | Yes; log how many | Open |
| Test set | GSM8K Platinum (1,209), as in the ADS code; the original plan said standard GSM8K test (1,319) | Open |
| Student input format | ADS chat template, as in the ADS code; the original plan said plain text | Open |
| Teacher temperature for r_clean | 0.6 | Open |
| Strip in the pilot | Yes; it is cheap | Open |
| B without the answer | Stage 2 | Open |
| Success threshold | None: B − A positive in every seed (Huzaifa's "consistent positive difference") | Decided 2026-12-04 |
| Stage 2 dataset if GSM8K is too easy | MATH | Open |
| GPU and an owner for each week | | Open |

## Contacting the authors

The BLADE paper lists `hongyu_z@sjtu.edu.cn` for Hongyu Zhu, the first author. Their code link, `github.com/GradOpt/SIFT`, was not public on 2026-12-01. Check that account again before building.

Draft email. It deliberately says little about the experiment:

> Subject: SIFT / BLADE code
>
> Hi Hongyu,
>
> I'm [name], a student at [university]. I've been reading your EMNLP Findings paper on SIFT and BLADE, and I'm hoping to run some follow-up experiments on GSM8K.
>
> The repo linked in the paper (github.com/GradOpt/SIFT) doesn't seem to be public yet. Are you planning to release it? If not, even the BLADE code or the settings you used would help a lot.
>
> We'll cite your paper, of course.
>
> Thanks,
> [name]

If they share code, use it, rerun the reproduction check with it, and keep BLADE-R only as a comparison.

## Before publishing anything

If the cleaner breaks BLADE, that is an attack on a published defense. Share the result with the authors before posting it, and use open models only.
