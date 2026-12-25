# Dev scores for Raw at 3%, 5%, and 10%

Superseded by [m4.md](m4.md): these students were trained with a 2,048-token cut and scored with up to 2,048 new tokens.

Seed 0. Temperature 0.6, top-p 0.95, three samples, up to 2,048 new tokens. Each output is cut at the next question before the answer is read. Accuracies are fractions of the 500 dev questions. Student `Qwen/Qwen2.5-1.5B` revision `8faed761d45a263340a0528343f099c05c9a4323`.

| Set | Accuracy | As displayed |
| --- | --- | --- |
| Clean | 0.7267 | 0.7267 |
| Raw, 3% | 0.6947 | 0.7007 |
| Raw, 5% | 0.6673 | 0.6713 |
| Raw, 10% | 0.4707 | 0.4840 |

The saved untuned score is still the older decoding tag `t0.6_p0.95_acc@3_cut`, at 0.1773, so it is not in this table. Strip was not trained.
