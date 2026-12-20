# Matched-budget comparison

At seed 2026, B9 adds dynamic cosine ranking to KL sensitivity (B6). The primary scope is projection. Full MLP and attention are extensions. The protected GPT-2 run is a post hoc control. Positive values indicate worse perplexity. Intervals are paired resamples of fixed token blocks or images.

- gpt2 (attention, test, 286520 targets) had PPL 10993.671 with B6 and 11050.262 with B9. Relative change was +0.51% (95% CI -0.19% to +1.21%).
- gpt2 (mlp, test, 286520 targets) had PPL 10560.361 with B6 and 13816.878 with B9. Relative change was +30.84% (95% CI +29.89% to +31.79%).
- gpt2 (projection, test, 286520 targets) had PPL 11170.625 with B6 and 11517.008 with B9. Relative change was +3.10% (95% CI +2.47% to +3.75%).
- gpt2 (projection_protected, test, 286520 targets) had PPL 56.235 with B6 and 55.031 with B9. Relative change was -2.14% (95% CI -2.30% to -1.99%).
- opt125m (attention, test, 286520 targets) had PPL 72.677 with B6 and 75.806 with B9. Relative change was +4.31% (95% CI +3.96% to +4.65%).
- opt125m (mlp, test, 286520 targets) had PPL 79.980 with B6 and 79.476 with B9. Relative change was -0.63% (95% CI -1.02% to -0.24%).
- opt125m (projection, test, 286520 targets) had PPL 71.846 with B6 and 69.794 with B9. Relative change was -2.86% (95% CI -3.04% to -2.67%).
- qwen2_5 (attention, test, 297909 targets) had PPL 1197.023 with B6 and 1281.985 with B9. Relative change was +7.10% (95% CI +6.36% to +7.84%).
- qwen2_5 (mlp, test, 297909 targets) had PPL 1241.166 with B6 and 1483.488 with B9. Relative change was +19.52% (95% CI +18.36% to +20.69%).
- qwen2_5 (projection, test, 297909 targets) had PPL 876.868 with B6 and 864.228 with B9. Relative change was -1.44% (95% CI -1.97% to -0.91%).
- smollm2 (attention, test, 303786 targets) had PPL 123.812 with B6 and 134.195 with B9. Relative change was +8.39% (95% CI +7.82% to +8.94%).
- smollm2 (mlp, test, 303786 targets) had PPL 158.385 with B6 and 174.725 with B9. Relative change was +10.32% (95% CI +9.75% to +10.89%).
- smollm2 (projection, test, 303786 targets) had PPL 111.155 with B6 and 115.524 with B9. Relative change was +3.93% (95% CI +3.62% to +4.24%).
- tinyllava (attention, held, 148486 targets) had PPL 2.978 with B6 and 2.981 with B9. Relative change was +0.10% (95% CI +0.01% to +0.19%).
- tinyllava (mlp, held, 148486 targets) had PPL 2.982 with B6 and 3.016 with B9. Relative change was +1.14% (95% CI +0.96% to +1.32%).
- tinyllava (projection, held, 148486 targets) had PPL 2.897 with B6 and 2.926 with B9. Relative change was +1.00% (95% CI +0.88% to +1.13%).
