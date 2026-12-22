# Redundancy-PTQ

**Can two Transformer layers safely share a lower precision budget if their outputs look alike?** This repository tests that question by switching selected weight matrices from INT4 to INT3 without retraining.

[Quick start](#quick-start) · [Experiments](docs/reproduction.md) · [한국어 가이드](docs/experiments.ko.md) · [한국어 발표 자료 (PDF, 23장)](docs/Redundancy-PTQ.pdf) · [Results](tables/primary.csv) · [Paper draft](paper/draft.md)

## Results

**Adding cosine similarity to KL sensitivity lowered perplexity on two of five models** when half of the MLP output projections were assigned INT3. OPT and Qwen improved over KL alone. Both still had higher perplexity than uniform INT4. The packed files were 2.04–2.76% smaller than INT4 under the same allocation budget. [File sizes](docs/validation.md)

![Perplexity change and layer sensitivity correlations for five models](figures/overview.png)

### Primary comparison at matched storage

| Model | Unquantized | INT4 | KL only (B6) | KL + dynamic cosine (B9) | Change [95% CI] |
|---|---:|---:|---:|---:|---:|
| GPT-2 | 44.650 | 11,316.194 | 11,170.625 | 11,517.008 | +3.10% [+2.47, +3.75] |
| OPT-125M | 49.516 | 65.071 | 71.846 | 69.794 | -2.86% [-3.04, -2.67] |
| Qwen2.5-0.5B | 21.304 | 684.592 | 876.868 | 864.228 | -1.44% [-1.97, -0.91] |
| SmolLM2-360M | 19.410 | 92.868 | 111.155 | 115.524 | +3.93% [+3.62, +4.24] |
| TinyLLaVA-1.5B | 2.423 | 2.863 | 2.897 | 2.926 | +1.00% [+0.88, +1.13] |

Lower perplexity is better. Each change is 100 × (B9 / B6 − 1). The first four rows use WikiText-2 test data with 286,520–303,786 prediction targets. TinyLLaVA uses 148,486 assistant tokens across 1,024 held-out images. Compare policies within each row. The intervals use 10,000 paired bootstrap samples of blocks or images with calibration seed 2026 fixed. [Seed variation](tables/seeds.csv) · [Layer diagnostics](tables/diagnostics.csv)

> [!WARNING]
> Uniform INT4 severely degraded GPT-2 and Qwen. In a post hoc GPT-2 control, keeping embeddings, normalization parameters and biases at 16 bits reduced INT4 perplexity to 52.48. B9 then scored 55.03 versus 56.24 for B6. This reversal limits conclusions about similarity.

### Does the effect carry over to other weights?

Each column shows the perplexity change for a separate assignment scope. Negative values favor B9. The 15 comparisons share evaluation data within each model. [Intervals and protected control](paper/results.md)

| Model | MLP output | Full MLP | Attention |
|---|---:|---:|---:|
| GPT-2 | +3.10% | +30.84% | +0.51% |
| OPT-125M | -2.86% | -0.63% | +4.31% |
| Qwen2.5-0.5B | -1.44% | +19.52% | +7.10% |
| SmolLM2-360M | +3.93% | +10.32% | +8.39% |
| TinyLLaVA-1.5B | +1.00% | +1.14% | +0.10% |

Across these scopes B9 lowered perplexity in 3 of 15 comparisons. The GPT-2 attention interval includes zero. On TinyLLaVA, ScienceQA-IMG accuracy went from 50.87% with B6 to 50.27% with B9. Mean POPE accuracy across three categories went from 70.67% to 69.90%. [Task scores](tables/downstream.csv) · [Runtime](tables/runtime.csv) · [Pair interactions](tables/interactions.csv)

## Quick start

Run the layer selectors on synthetic activations with just Python and NumPy. No GPU, data or pretrained weights are needed.

```bash
git clone https://github.com/Minjea31/Redundancy-PTQ.git
cd Redundancy-PTQ
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4
PYTHONPATH=src python examples/select_layers.py
bash scripts/test_cpu.sh
```

The example prints the six layer indices selected by each policy. To regenerate the overview from the published tables, install Matplotlib and pandas and run `python scripts/overview.py`. For GPU experiments, start with the [reproduction guide](docs/reproduction.md).

## What changes at each step?

1. **Measure sensitivity.** Starting from uniform INT4, switch one projection at a time to INT3. Measure forward KL from the reference next-token distribution.
2. **Measure similarity.** For each layer, find the most similar remaining INT4 peer on the same examples.
3. **Allocate bits.** Rank high similarity and low sensitivity equally. Switch the best candidate to INT3 and update the ranks. Only the candidate set changes.
4. **Check the trade-off.** Pack the codes, reload the checkpoint and compare policies at equal byte budgets. The reference implementation unpacks weights for dense inference. File compression alone does not imply faster generation.

| Comparison | Implementation | Purpose |
|---|---|---|
| KL-only, static and dynamic selection | [allocation.py](src/allocation.py) | Separate sensitivity from the effect of reranking |
| Cosine, linear CKA, SVD and [SVCCA](https://arxiv.org/abs/1706.05806) | [metrics.py](src/metrics.py) · [svcca.py](src/svcca.py) | Test alternative definitions of similarity |
| Shared high-KL examples | [overlap.py](src/overlap.py) | Avoid concentrating risk on the same examples |
| INT3 and INT4 storage | [packing.py](src/packing.py) | Store eight codes in three or four bytes plus group metadata |

The [exploratory CPU probe](tables/cpu_probe.csv) uses a single prediction per validation block. Its uncertainty intervals include zero for SVCCA on both models. The shared-risk rule chose the same six layers as KL alone in both runs. The [research notes](docs/reproduction.md#exploratory-policies) describe the separate evaluation protocol.

## Project map

- [src](src/) contains loaders, packing, selection, evaluation and inference benchmarks.
- [scripts](scripts/) contains data preparation, the resumable queue and figure generators.
- [tests](tests/) covers numerical edge cases, tied weights, packing and budget checks.
- [tables](tables/) and [figures](figures/) contain aggregate results. The [paper directory](paper/) includes an early manuscript and references.

## Research context

[CoopQ](https://arxiv.org/abs/2509.15455) studies interactions between quantized layers. [Basis Sharing](https://arxiv.org/abs/2410.03765) studies shared decompositions. Our experiment keeps each layer's weights separate and tests the value of similarity for selecting precision. We have not benchmarked against either implementation.

The project organization draws on [LLM-AWQ](https://github.com/mit-han-lab/llm-awq), [SmoothQuant](https://github.com/mit-han-lab/smoothquant) and [GPTQ](https://github.com/IST-DASLab/gptq). No model weights, benchmark examples or third-party runtime sources are distributed here. Original model and dataset terms apply.
