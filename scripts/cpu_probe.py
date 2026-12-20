"""Exploratory, independent of the main GPU queue. Only reads the held split."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D

from evaluation import policies
from metrics import bootstrap
from models import resolve_model
from packing import chunks, restore
from study import groups, text_batches


@torch.inference_mode()
def probe(name):
    path = Path("results") / name / "full/projection"
    with np.load(path / "stats.npz") as raw:
        plans, _ = policies(dict(raw), "all")
    modeldir = resolve_model(name)
    model = AutoModelForCausalLM.from_pretrained(modeldir, local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(modeldir, local_files_only=True)
    _, targets = groups(model, name, "projection")
    index = {v[0]: i for i, v in enumerate(targets)}
    bank = {}
    for n, p in model.named_parameters():
        flip = isinstance(
            model.get_submodule(n.rsplit(".", 1)[0]), Conv1D
        ) and n.endswith(".weight")
        raw = (p.T if flip else p).half()
        for b in (4, 3) if n in index else (4,):
            packed = chunks(raw, b)
            q = restore(*packed, raw.shape)
            q = q.T if flip else q
            if n in index:
                bank[index[n], b] = q
            if b == 4:
                p.copy_(q)
    batches = list(text_batches(tokenizer, "held", 64, 4))
    backbone = model.transformer if name == "gpt2" else model.model
    scores = {}
    for method in ["B6", "B9", "svcca", "overlap"]:
        ids = tuple(plans[method + "_50_2026"]["layers"])
        if ids not in scores:
            for n, i in index.items():
                model.get_parameter(n).copy_(bank[i, 3 if i in ids else 4])
            outputs = []
            for inputs, y, _ in batches:
                hidden = backbone(
                    input_ids=inputs["input_ids"][:, :128], use_cache=False
                ).last_hidden_state
                outputs.append(
                    cross_entropy(
                        model.lm_head(hidden[:, -1]), y[:, 128], reduction="none"
                    )
                )
            scores[ids] = torch.cat(outputs).double().numpy()
        losses = scores[ids]
        if method == "B6":
            ref = losses
        lo, hi = bootstrap(losses - ref, np.ones_like(losses))
        assert np.isfinite(losses).all()
        row = dict(
            model=name,
            method=method,
            targets=len(losses),
            mean_nll=losses.mean(),
            relative_pct=100 * np.expm1((losses - ref).mean()),
            low=100 * lo,
            high=100 * hi,
            layers=" ".join(map(str, ids)),
        )
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    torch.set_num_threads(4)
    rows = [row for name in ["gpt2", "opt125m"] for row in probe(name)]
    with open("tables/cpu_probe.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
