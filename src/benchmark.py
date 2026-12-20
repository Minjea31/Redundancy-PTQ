"""Packed GPU inference using layer hooks. Compare against materialized FP16."""

import statistics
import time

import torch
from safetensors.torch import load_file
from transformers.pytorch_utils import Conv1D

from packing import reload_weights, restore
from study import Path, args, load, write


def attach(model, path):
    state = load_file(str(path))
    canonical = {id(p): n for n, p in model.named_parameters()}
    shapes = {n: p.shape for n, p in model.named_parameters()}
    planes = {
        n: (state[n + ".planes"].cuda(), state[n + ".max"].cuda())
        for n in shapes
        if n not in state
    }

    def pre(module, inputs):
        for k, p in module.named_parameters(recurse=False):
            n = canonical[id(p)]
            if n not in planes:
                continue
            flip = isinstance(module, Conv1D) and k == "weight"
            x = restore(*planes[n], shapes[n][::-1] if flip else shapes[n])
            p.data = (x.t() if flip else x).contiguous().to(p.dtype)

    def post(module, inputs, output):
        for p in module.parameters(recurse=False):
            if canonical[id(p)] in planes:
                p.data = p.new_empty(0)

    for mod in model.modules():
        if any(canonical[id(p)] in planes for p in mod.parameters(recurse=False)):
            mod.register_forward_pre_hook(pre)
            mod.register_forward_hook(post)
            post(mod, None, None)


@torch.inference_mode()
def main(a):
    path = (
        Path("results")
        / a.name
        / (f"pilot{a.pilot}" if a.pilot else "full")
        / "projection"
    )
    for label in ("B1", "B9_50_2026"):
        t, m, p = load(a.name)
        fp = path / (label + ".safetensors")
        reload_weights(m, fp)
        if a.name == "smollm2":
            m.bfloat16()
        if p is None:
            kw = dict(
                input_ids=torch.tensor(
                    [t.encode(Path("data/held.txt").read_text()[:4000])[:256]],
                    device="cuda",
                )
            )
        else:
            import json

            from runtime import batch_inputs

            from models import OLD

            img = json.loads(Path("data/images_held.json").read_text())[0]["image"]
            ids, images, mask, _ = batch_inputs(
                t, m, p, [OLD / img], ["Describe this image."]
            )
            kw = dict(input_ids=ids, images=images, attention_mask=mask)

        def run():
            return m(**kw, use_cache=False).logits[:, -1].clone()

        ref = run()
        results = {}
        for mode in ("expanded", "packed"):
            if mode == "packed":
                attach(m, fp)
            torch.cuda.empty_cache()
            for _ in range(2):
                pred = run()
            torch.testing.assert_close(pred, ref, rtol=0, atol=0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(10):
                start = time.perf_counter()
                run()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            results[mode] = dict(
                seconds=times,
                median_ms=statistics.median(times) * 1000,
                prompts_per_second=len(times) / sum(times),
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
        write(path / (label + "_profile.json"), results)
        print(label, results)
        m = None


if __name__ == "__main__":
    main(args())
