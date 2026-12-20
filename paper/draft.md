# Does cross-layer redundancy improve mixed-precision post-training quantization?

## Abstract

We test whether measuring similarity between Transformer blocks helps allocate a fixed budget of low-precision weights. Our selection rule ranks layers using both their individual sensitivity to quantization and their similarity to layers still kept at higher precision. With the same number of INT3 projections, we observe opposing effects on GPT-2 and OPT-125M. Quantizing the full parameter set severely degrades GPT-2, motivating a separate embedding and normalization control. Results are preliminary. The study covers small decoders and one vision-language model.

## Motivation and related work

When two layers produce similar output directions on the same examples, reducing the precision of one might be less harmful if the other retains its precision. This is a testable hypothesis. Similarity alone does not establish functional substitution. Residual stream anisotropy, layer depth, activation norm, and token identity can all produce correlations.

[CoopQ](https://arxiv.org/abs/2509.15455) models interactions among quantized layers using cooperative game theory. [Basis Sharing](https://arxiv.org/abs/2410.03765) compresses weight matrices by sharing a decomposition. We instead update a similarity-based ranking after each discrete assignment while retaining separate weights. A static ranking and a KL-only policy isolate the incremental value of this update. We include linear CKA following [Kornblith et al.](https://arxiv.org/abs/1905.00414) to test sensitivity to the choice of similarity estimator. These are conceptual comparisons. A performance comparison with published implementations remains open.

## Methods

For each decoder layer i, we collect the MLP output projection at the middle valid next-token prediction position of each calibration example. The text-only input consists of 256-token blocks. For [TinyLLaVA](https://arxiv.org/abs/2402.14289), targets are assistant tokens and a separate diagnostic samples the center image patch. The default reference is W4. We round the original weights to the nearest signed code using a separate half-precision absolute maximum for each group of 128 contiguous elements. Groups can straddle rows. The symmetric code ranges are −7 to 7 and −3 to 3. Each code is stored in four or three bit planes. Each unique parameter, including tied embeddings, contributes once to the payload.

Let r(i,j) be the average cosine of the two output vectors over examples. Let s(i) denote the mean forward KL divergence from W4 predictions to predictions after converting projection i to W3. The set H initially includes all layers. At each step, compute the percentile rank of the largest r(i,j) for j in H excluding i, and subtract the percentile rank of s(i), both ranks computed within H. Select the highest-scoring layer, break ties by layer index, and remove it from H. This reranks candidates using fixed statistics. No retraining occurs. The primary policy uses equal weights on both terms. A single-layer ranking by increasing s(i) is the primary comparator.

## Protocol

We use the first 67% of WikiText-2 raw validation rows for calibration candidates and the remaining rows for validation. Each model draws 512 of the first 640 complete blocks for selection. The independent validation endpoint uses 256 blocks. The raw test partition is scored in non-overlapping blocks with a fresh context per block. We score every within-block transition, including the final partial block. A model's tokenizer fixes its target count. Perplexity comparisons are within model.

For image experiments we select 1,024 of 2,048 unique candidates and reserve another 1,024 images for response-token evaluation. We exclude byte-identical benchmark images. The independent generation endpoints are ScienceQA-IMG and the three POPE categories. The protocol uses deterministic generation with up to 32 new tokens.

The primary contrast fixes half of the MLP output projections at three bits. We compute the relative change in perplexity from paired differences in summed NLL divided by the number of valid tokens. We resample the evaluation blocks or images 10,000 times and give percentile intervals conditional on a fixed policy. Seed variation is reported separately. Text blocks within one article may be correlated. Intervals do not account for dependence across adjacent blocks or selection across multiple endpoints. Auxiliary pair diagnostics use the excess NLL for simultaneous versus individual interventions.

## Preliminary results

The first full WikiText-2 runs at seed 2026 used 286,520 prediction targets each. OPT-125M decreased from 71.85 to 69.79 perplexity at the matched budget, a relative change of −2.86% (95% interval −3.04% to −2.67%). Its uniform INT4 reference scored 65.07. GPT-2 increased from 11,170.63 to 11,517.01 (+3.10%, 95% interval +2.47% to +3.75%). Its uniform INT4 reference scored 11,316.19 against 44.65 in FP16. See [updated estimates](results.md) and [machine-readable results](../tables/primary.csv) for completed contrasts.

## Limitations and follow-up

In a 16-block GPT-2 diagnostic, independent RTN reconstruction agreed with the serialized tensors. Restoring biases, normalization parameters, and embeddings reduced perplexity from 10,506.24 to 59.27. This control was added after inspection. It must be reported separately. SmolLM2 exhibited FP16 overflow during a single-layer intervention. Its run uses BF16 computation from the same FP16 source with FP16 group maxima. The B0 label denotes the unquantized reference in each run. Packed inference includes Python hooks and unpacking. Payload savings do not imply hardware acceleration. Results cannot establish generalization to large models or other vision-language families.

## Exploratory analysis of separate calibration inputs

We split the 640 calibration candidates into 512 scoring examples and 128 probe examples using seed 2026. Mean KL from individual layer interventions had rank correlations of 0.82, 0.97 and 0.98 with probe KL on GPT-2, OPT-125M and Qwen2.5-0.5B. The corresponding correlations for maximum peer SVCCA were 0.54, −0.05 and 0.46. A stable ranking of individual interventions does not establish that choosing layers independently minimizes their joint loss. These are descriptive results for 12, 12 and 24 layers. The split was examined after preliminary experiments and is separate from the WikiText-2 test comparison.

We also measured how frequently the same calibration inputs appeared in two layers' highest KL deciles. Penalizing the largest overlap with projections already downgraded did not change the six chosen indices on GPT-2 or OPT at the initial penalty of 0.25. This is a null result for the selection heuristic. [Probe data](../tables/cpu_probe.csv) and [diagnostic correlations](../tables/diagnostics.csv) are included for replication.
