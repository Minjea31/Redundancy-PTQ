# Redundancy-PTQ

**Can two Transformer layers safely share a lower precision budget if their outputs look alike?** This repository tests that question by switching selected weight matrices from INT4 to INT3 without retraining.

[Quick start](#quick-start) · [Experiments](docs/reproduction.md) · [한국어 가이드](docs/experiments.ko.md) · [Results](tables/primary.csv) · [Paper draft](paper/draft.md)

![Paired perplexity changes on GPT-2 and OPT and cross-sample sensitivity correlations on three models](figures/overview.png)

## Findings so far

At the same storage budget, adding cosine similarity to the KL ranking helped OPT-125M and hurt GPT-2. Neither policy recovered the uniform INT4 perplexity on both models. **The benefit of similarity depends on the model.**

| WikiText-2 test | FP16 | INT4 | KL only | KL + dynamic cosine | Relative change vs. KL [95% CI] |
|---|---:|---:|---:|---:|---:|
| GPT-2 | 44.65 | 11,316.19 | 11,170.63 | 11,517.01 | +3.10% [2.47, 3.75] |
| OPT-125M | 49.52 | 65.07 | 71.85 | 69.79 | −2.86% [−3.04, −2.67] |

Lower perplexity is better. Each row covers 286,520 predictions, with one calibration seed and paired bootstrap intervals over text blocks. We reduced 6 of 12 MLP output projections to INT3. That shrank the full checkpoint by **2.76% on GPT-2** and **2.74% on OPT** relative to uniform INT4. Both selection policies have the same payload.

> [!WARNING]
> GPT-2 loses most of its predictive quality when every parameter is quantized. On a 16-block diagnostic, restoring embeddings, normalization and biases reduced PPL from 10,506 to 59.27. We keep the original result visible and track the protected-weight control separately. See [validation notes](docs/validation.md).

The right panel compares layer rankings estimated from 512 inputs against single-layer KL on 128 separate inputs. Direct KL is the most consistent predictor across the three models. The cosine, CKA and SVCCA correlations change sign. These correlations measure stability across examples. They cannot establish whether one layer compensates for another. [Raw measurements](tables/diagnostics.csv)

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

## Experiment coverage

| Model | Decoder layers | Output projection | Evidence in this snapshot |
|---|---:|---|---|
| GPT-2 | 12 | `mlp.c_proj` | Full test comparison and diagnostics |
| OPT-125M | 12 | `fc2` | Full test comparison and diagnostics |
| SmolLM2-360M | 32 | `mlp.down_proj` | BF16 pilot after FP16 overflow |
| Qwen2.5-0.5B | 24 | `mlp.down_proj` | Calibration diagnostics |
| TinyLLaVA-1.5B | 22 | `mlp.down_proj` | Image-conditioned pilot and generation checks |

The [exploratory CPU probe](tables/cpu_probe.csv) uses a single prediction per validation block. Its uncertainty intervals include zero for SVCCA on both models. The shared-risk rule chose the same six layers as KL alone in both runs. The [research notes](docs/reproduction.md#exploratory-policies) describe the separate evaluation protocol.

## Project map

- [src](src/) contains loaders, packing, selection, evaluation and inference benchmarks.
- [scripts](scripts/) contains data preparation, the resumable queue and figure generators.
- [tests](tests/) covers numerical edge cases, tied weights, packing and budget checks.
- [tables](tables/) and [figures](figures/) contain aggregate results. The [paper directory](paper/) includes an early manuscript and references.

## Research context

[CoopQ](https://arxiv.org/abs/2509.15455) studies interactions between quantized layers. [Basis Sharing](https://arxiv.org/abs/2410.03765) studies shared decompositions. Our experiment keeps each layer's weights separate and tests the value of similarity for selecting precision. We have not benchmarked against either implementation.

The project organization draws on [LLM-AWQ](https://github.com/mit-han-lab/llm-awq), [SmoothQuant](https://github.com/mit-han-lab/smoothquant) and [GPTQ](https://github.com/IST-DASLab/gptq). No model weights, benchmark examples or third-party runtime sources are distributed here. Original model and dataset terms apply.
