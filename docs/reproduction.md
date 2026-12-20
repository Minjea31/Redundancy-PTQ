# Reproducing the experiments

The [NumPy example](../examples/select_layers.py) runs without the GPU environment. The following instructions reproduce the local Linux study. Start from the repository root. All experiment commands use local files and offline loading.

## Language models

Use Python 3.10 and a CUDA build of PyTorch 2.1.2. Install the remaining packages from [requirements.txt](../requirements.txt). Set `PTQ_PYTHON` explicitly to use your environment. The wrapper also recognizes a local Conda environment named LLAVA.

```bash
python -m pip install -r requirements.txt
export PTQ_PYTHON="$(command -v python)"
python scripts/text.py
./run src/study.py gpt2 --pilot 16
./run src/study.py gpt2 --stage main
./run src/study.py gpt2 --stage all
./run src/benchmark.py gpt2
./run scripts/report.py
```

Before running, place the chosen checkpoints and [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext) validation and test Parquet files in the Hugging Face cache. The default is `~/.cache/huggingface/hub`. Pin model snapshots to the revisions in [registry.json](../configs/models/registry.json). Source identifiers are [openai-community/gpt2](https://huggingface.co/openai-community/gpt2), [facebook/opt-125m](https://huggingface.co/facebook/opt-125m), [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) and [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B). The WikiText snapshot is `b08601e04326c79dfdd32d625aee71d232d685c3`.

Use separate output directories or worktrees when changing inputs, source checkpoints or arithmetic. Cached losses are keyed by the precision assignment within a model, run size and scope. A cached result does not authenticate the source checkpoint.

## Multimodal evaluation

TinyLLaVA additionally requires the local [TinyLLaVA-PruneQuant](https://github.com/Minjea31/TinyLLaVA-PruneQuant) workspace, its legacy TinyLLaVA environment, separate SigLIP checkpoint, training image pools, POPE and ScienceQA-IMG. Set `TINYLLAVA_ROOT` to its location. These large data assets and runtime files are external dependencies. Text-only experiments do not import the image pipeline.

```bash
./run scripts/images.py
./run src/study.py tinyllava --pilot 2 --stage main
./run src/tasks.py tinyllava --pilot 2
```

The full queue requires all five models, data hashes matching the reference workspace and one available CUDA GPU. Use `bash scripts/suite.sh` to run or resume it and `python scripts/status.py` to inspect progress. Logs and intermediate tensors stay in the ignored results directory. The queue is compute intensive. A pilot is recommended before the full sweep.

## Exploratory policies

The original comparison fixes seed 2026 and half the MLP output projections. Additional policies are evaluated only on the held partition. They do not change B6 or B9.

- **SVCCA** centers activations, retains up to 99% variance subject to a rank cap of 16 and one third of the centered sample dimension, and averages canonical correlations. The cap reduces sample-space saturation. Constant layers score zero.
- **Tail overlap** assigns each layer mass on the largest 10% of its per-example KL values, splitting boundary ties evenly. It starts with the lowest mean KL. For each subsequent layer it minimizes the original KL percentile plus 0.25 times its largest tail overlap with a projection already selected. The penalty is exploratory. Joint interventions must validate whether overlapping inputs imply adverse interactions.
- **Cross-sample diagnostic** uses a seed-2026 permutation of 640 calibration blocks. It estimates each layer's maximum peer similarity on 512 blocks, then compares it with mean single-layer KL on the other 128 using Spearman rank correlation. The KL column compares means on the two partitions. The multimodal version splits 2,048 calibration candidates equally. These results differ from the same-input correlations in [correlations.csv](../tables/correlations.csv).
- **CPU probe** loads the original weights, rounds through FP16 and the actual packed representation, and evaluates dense FP32 on the first 64 held blocks. Each prediction uses a 128-token prefix. The target is token 129. Intervals use paired resampling. This is an exploratory position-level check, separate from the full GPU test.

```bash
# Requires previously generated projection statistics
./run scripts/diagnostics.py
./run scripts/cpu_probe.py   # requires both GPT-2 and OPT-125M
./run scripts/overview.py
./run -m unittest discover tests
```

The CSVs contain relative changes in percent. Negative values favor the proposed selector. A PPL increase under joint quantization does not prove that the affected layers perform the same function.
