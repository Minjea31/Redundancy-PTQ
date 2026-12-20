"""Check every parameter against independent simulated RTN and isolate small tensors."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from models import load
from packing import reload_weights
from study import forward, text_batches


@torch.inference_mode()
def check():
    t, m, _ = load("gpt2")
    fp = {k: w.cpu().clone() for k, w in m.named_parameters()}
    batch = list(text_batches(t, "held", 16, 8))

    def ppl():
        s = torch.cat([forward(m, b) for b in batch]).sum(0)
        return math.exp(float(s[0] / s[1]))

    print("float", ppl())
    reload_weights(m, Path("results/gpt2/pilot16/projection/B1.safetensors"))
    for n, p in m.named_parameters():
        x = fp[n].cuda()
        if n.endswith("weight") and isinstance(
            m.get_submodule(n.rsplit(".", 1)[0]), Conv1D
        ):
            x = x.T
        flat = x.flatten().float()
        g = F.pad(flat, (0, (-len(flat)) % 128)).view(-1, 128)
        a = g.abs().amax(1, keepdim=True)
        ref = (
            ((g / a.clamp_min(1e-12) * 7).round() * a / 7)
            .half()
            .flatten()[: len(flat)]
            .view_as(x)
        )
        assert torch.equal(
            ref, p if p.shape == x.shape and x.is_contiguous() else p.T
        ), n
    print("independent RTN verified", ppl())
    for tag, fn in [
        ("restore norms/bias", lambda n, x: x.ndim == 1),
        ("restore embeddings too", lambda n, x: ".wte." in n or ".wpe." in n),
    ]:
        for n, p in m.named_parameters():
            if fn(n, p):
                p.copy_(fp[n])
        print(tag, ppl())


check()
