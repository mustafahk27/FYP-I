# Background

Anti-distillation defenses change what a model outputs so that people still get correct answers, but a smaller model trained on those outputs learns less. This page gives the minimum context for the experiment.

## Notation

```
x  -> Teacher -> (x, r, y)       question x, reasoning trace r, final answer y
(x, r, y) -> Student : A_0 -> A_1  the student's weights move from A_0 to A_1 by fine-tuning
```

| Symbol | Meaning |
| --- | --- |
| r_clean | The teacher's normal reasoning for a question |
| r_def | The defended copy of that same reasoning (here: BLADE-protected) |
| r_approx | A cleaner model's repair of r_def |
| Proxy | A small model the defender uses as a stand-in for the unknown student |
| Distillation | Fine-tuning a student on the teacher's text, by supervised fine-tuning (SFT) |

## Assumptions most defense papers make

| Assumption | If it is false |
| --- | --- |
| The teacher is closed; every output passes through the defense | With open weights, the attacker runs the model without it (DOGe is the exception: it changes the weights) |
| The attacker sees the full reasoning r | Hidden or summarized r leaves less to poison |
| The attacker trains on (x, r, y) directly, without rewriting or filtering | The poison may be cleaned off; most papers do not test this |
| The proxy behaves like the real student | The poison may not transfer |
| y stays correct | Users would notice a broken defense |

## The defenses, by what they change

| Defense | What changes | When | Link |
| --- | --- | --- | --- |
| ADS (Antidistillation Sampling) | How each next token is picked, guided by a proxy's gradient | While the teacher writes | [Savani et al. 2025](https://arxiv.org/abs/2504.13146) |
| DOGe | The teacher's last layer, trained to diverge from a proxy on reasoning tokens | Once, before release | [Li et al. 2025](https://arxiv.org/abs/2505.19504) |
| PART | Self-talk removed and sub-conclusions moved before their steps, by a small rewriter | After writing | [Ding et al. 2025](https://arxiv.org/abs/2510.11545) |
| Trace rewriting | An LLM rewrites r to degrade it | After writing | [Ma et al., ACL 2026](https://aclanthology.org/2026.acl-long.519.pdf) |
| TARS (thought anchor removal) | Key sentences deleted from r | After writing | [Hartman et al. 2026](https://arxiv.org/abs/2604.23238) |
| Style steering | Activations steered so r has a hard-to-learn style | While the teacher writes | [Ngo and Chattopadhyay 2026](https://arxiv.org/abs/2611.17772) |
| BLADE | Hidden Unicode edits in the most answer-relevant tokens | After writing | [Zhu et al., EMNLP Findings 2026](https://aclanthology.org/2026.findings-emnlp.867/) |
| Summaries | Only a summary of r is shown | Provider setting | Used by major API providers |

## Attacks already tested

| Attack | Against | Result |
| --- | --- | --- |
| SIFT: train with credit assignment instead of plain SFT | ADS, DOGe | Up to 21 points better than plain SFT ([Zhu et al.](https://aclanthology.org/2026.findings-emnlp.867/)) |
| Ask 4 times, keep the best trace, strip repetition | ADS | MATH student 7.9% to 11.0% ([Hartman et al.](https://arxiv.org/abs/2604.23238)) |
| Delete repeated text | ADS | Recovers much of the reported effect ([Libon et al. 2026](https://arxiv.org/abs/2606.25059)) |
| Reinforcement learning after distillation | ADS, summaries | Low to mild ADS poison mostly undone ([arXiv 2609.35699](https://arxiv.org/abs/2609.35699)) |
| Expand summaries back into full traces with a model | Summaries | Matches full traces after RL ([arXiv 2609.35699](https://arxiv.org/abs/2609.35699)) |
| Weak paraphraser (Parrot, DIPPER) | Trace rewriting, style steering | No recovery |
| Strong LLM rewriter (Qwen2.5-14B) | Style steering | Traces became easy to learn from again ([Ngo and Chattopadhyay](https://arxiv.org/abs/2611.17772)) |
| Normalization, stripping, spelling and grammar tools, OCR | BLADE | None reached the untuned student on GSM8K; OCR came closest ([Zhu et al.](https://aclanthology.org/2026.findings-emnlp.867/)) |

One caution: the trace-rewriting result is weak evidence. Its released GSM8K rewrites shrank from a median of 240 words to 2 ([The Distillation Game, arXiv 2605.22737](https://arxiv.org/abs/2605.22737)), so a paraphraser had little left to recover.

## The gap this repo tests

No paper we found runs an instruction-following language model as the cleaner against BLADE. A language model can often read past look-alike letters and invisible characters. Reversed (BiDi) text and damaged numbers are harder. Whether its repair carries knowledge from r_def, rather than simply re-solving the problem, is what conditions B and A separate.
