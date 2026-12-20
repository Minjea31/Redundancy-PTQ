"""Offline single GPU study. All selection statistics use the fit partition only."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from metrics import subspace
from models import NAMES, OLD, load
from packing import Bank


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist())
    )
    tmp.replace(path)


def groups(model, name, scope):
    if name == "gpt2":
        prefix, mlp, att = "transformer.h", "mlp.c_proj", "attn.c_proj"
    elif name == "opt125m":
        prefix, mlp, att = "model.decoder.layers", "fc2", "self_attn.out_proj"
    else:
        prefix, mlp, att = "model.layers", "mlp.down_proj", "self_attn.o_proj"
    ids = list(range(len(model.get_submodule(prefix))))
    nodes = [f"{prefix}.{i}." + (att if scope == "attention" else mlp) for i in ids]
    targets = []
    for i, node in enumerate(nodes):
        pref = f"{prefix}.{i}."
        if scope == "projection":
            keys = [node + ".weight"]
        else:
            parts = (
                ("attn.", "self_attn.")
                if scope == "attention"
                else ("mlp.", "fc1.", "fc2.")
            )
            keys = [
                k
                for k, p in model.named_parameters()
                if k.startswith(pref)
                and k[len(pref) :].startswith(parts)
                and p.ndim == 2
            ]
        targets.append(keys)
    assert len(
        {sum(model.get_parameter(k).numel() for k in g) for g in targets}
    ) == 1 and all(targets)
    return nodes, targets


def text_batches(t, part, n, bs):
    ids = t.encode(
        Path("data/" + part + ".txt").read_text(),
        add_special_tokens=False,
        verbose=False,
    )
    if part == "fit":
        ids = ids[: n * 256]
    if part == "held":
        ids = ids[: min(n, 256) * 256]
    if part == "test" and n < 512:
        ids = ids[: n * 256]
    chunks = [ids[i : i + 256] for i in range(0, len(ids), 256) if len(ids) - i >= 2]
    for i in range(0, len(chunks), bs):
        rows = chunks[i : i + bs]
        x = torch.tensor([r + [0] * (256 - len(r)) for r in rows])
        y = x.clone()
        for j, r in enumerate(rows):
            y[j, len(r) :] = -100
        yield dict(input_ids=x), y, None


def image_batches(t, m, p, part, n, bs, base):
    from calibrate_quant_error import input_batches
    from common import sha256

    samples = json.loads(Path("data/images_" + part + ".json").read_text())[:n]
    t.pad_token = t.unk_token
    for row in samples:
        if sha256(OLD / row["image"]) != row["image_sha256"]:
            raise ValueError("image hash changed")
        for k in ("input_ids", "labels"):
            row[k] = torch.tensor(row[k])
    for _, ids, mask, labels, pixels in input_batches(samples, t, m, p, bs):
        _, pos, mask, _, emb, y = m.prepare_inputs_labels_for_multimodal(
            ids.cuda(), None, mask.cuda(), None, labels.cuda(), pixels.cuda()
        )
        yield (
            dict(inputs_embeds=emb.cpu(), attention_mask=mask.cpu()),
            y.cpu(),
            (ids == -200).long().argmax(1) + 364,
        )


def forward(m, batch, fit=False, record=None):
    args, y, vision = batch
    rows = torch.arange(len(y))
    mask = y[:, 1:] != -100
    if fit:
        # One evenly centered target per document/image, with its causal prefix.
        pos = torch.stack([v.nonzero()[int(v.sum()) // 2, 0] for v in mask])
        if record is not None:
            record.update(rows=rows, pos=pos, vision=vision)
    else:
        rows, pos = mask.nonzero(as_tuple=True)
    net = m.transformer if hasattr(m, "transformer") else m.model
    hidden = net(
        **{k: x.cuda() for k, x in args.items()}, use_cache=False, return_dict=True
    ).last_hidden_state
    h = hidden[rows, pos]
    if fit:
        return m.lm_head(h).float().log_softmax(-1)
    labels = y[rows, pos + 1].cuda()
    loss = torch.cat(
        [
            F.cross_entropy(m.lm_head(a).float(), b, reduction="none")
            for a, b in zip(h.split(256), labels.split(256))
        ]
    )
    totals = torch.zeros(len(y), device="cuda", dtype=torch.float64).scatter_add_(
        0, rows.cuda(), loss.double()
    )
    return torch.stack((totals, mask.sum(1).cuda()), 1).cpu()


def capture(m, nodes, batches):
    cache = defaultdict(list)
    state = {}

    def hook(i):
        def grab(mod, args, out):
            x = out.view(len(state["rows"]), -1, out.shape[-1])
            cache[i].append(x[state["rows"], state["pos"]].cpu())
            if state["vision"] is not None:
                cache[~i].append(x[state["rows"], state["vision"]].cpu())

        return grab

    handles = [
        m.get_submodule(n).register_forward_hook(hook(i)) for i, n in enumerate(nodes)
    ]
    try:
        refs = [forward(m, b, True, state).cpu() for b in batches]
    finally:
        for h in handles:
            h.remove()

    def stack(keys):
        return torch.stack([torch.cat(cache[i]).float() for i in keys])

    return (
        refs,
        stack(range(len(nodes))),
        stack([~i for i in range(len(nodes))]) if -1 in cache else None,
    )


def pairwise(v):
    x = F.normalize(torch.stack(v).flatten(1).float(), dim=1)
    return (x @ x.T).cpu().numpy()


def analyze(bank, nodes, targets, batches, path):
    bank.apply()
    m = bank.model
    refs, x, vis = capture(m, nodes, batches)
    print("W4 calibration", x.shape)
    kl = []
    act = []
    weight = []
    w = []
    e = []
    v = []
    for i, keys in enumerate(targets):
        f = path / f"layer{i}.npz"
        name = nodes[i] + ".weight"
        a = bank.matrix(name)
        w.append(a.flatten().cpu())
        err = bank.value(name, 4)
        e.append((a - (err.T if name in bank.trans else err)).flatten().cpu())
        torch.manual_seed(2026 + i)
        v.append(torch.svd_lowrank(a.float(), q=12, niter=3)[2][:, :8].T.cpu().numpy())
        weight.append(
            sum(
                float((bank.value(k, 3).float() - bank.raw[k].cuda()).square().sum())
                for k in keys
            )
            / sum(bank.raw[k].numel() for k in keys)
        )
        if not f.exists():
            bank.apply(set(keys))
            out = []

            def grab(mod, args, z):
                z = z.reshape(len(state["rows"]), -1, z.shape[-1])
                out.append(z[state["rows"], state["pos"]].cpu())

            handle = m.get_submodule(nodes[i]).register_forward_hook(grab)
            state = {}
            diffs = []
            try:
                for b, r in zip(batches, refs):
                    q = forward(m, b, True, state)
                    r = r.cuda()
                    diffs.append((r.exp() * (r - q)).sum(-1).cpu())
            finally:
                handle.remove()
            d = torch.cat(diffs).numpy()
            if not np.isfinite(d).all():
                raise ValueError("invalid KL")
            temp = f.with_suffix(".tmp.npz")
            np.savez(
                temp,
                kl=d,
                act=(torch.cat(out).float() - x[i]).square().mean(-1).numpy(),
            )
            temp.replace(f)
        with np.load(f) as z:
            kl.append(z["kl"])
            act.append(z["act"])
        print("layer", i, round(float(np.mean(kl[-1])), 6))
    bank.apply()
    random = np.random.default_rng(2026).normal(size=np.shape(v))
    bases = np.linalg.qr(random.transpose(0, 2, 1))[0].transpose(0, 2, 1)
    data = dict(
        x=x.numpy(),
        kl=kl,
        act=act,
        weight=weight,
        svd=subspace(v),
        null=subspace(bases),
        weight_cos=pairwise(w),
        error_cos=pairwise(e),
    )
    if vis is not None:
        data["vision"] = vis.numpy()
    np.savez(path / "stats.tmp.npz", **data)
    (path / "stats.tmp.npz").replace(path / "stats.npz")


def args():
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=NAMES)
    p.add_argument("--protected", action="store_true")
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument(
        "--scope", choices=["projection", "mlp", "attention"], default="projection"
    )
    p.add_argument("--stage", choices=["stats", "main", "all"], default="all")
    return p.parse_args()


@torch.inference_mode()
def main(a):
    start = time.time()
    torch.manual_seed(2026)
    t, m, p = load(a.name)
    name = a.name
    path = (
        Path("results")
        / name
        / (f"pilot{a.pilot}" if a.pilot else "full")
        / (a.scope + ("_protected" if a.protected else ""))
    )
    path.mkdir(parents=True, exist_ok=True)
    nodes, targets = groups(m, name, a.scope)
    bank = Bank(m, a.protected)
    if name == "smollm2":
        m.bfloat16()  # FP16 overflow in layer-2 INT3 intervention

    if any(bank.params[n] is not p for n, p in m.named_parameters()):
        raise RuntimeError("dtype conversion replaced Parameters")

    def get(part, base=4):
        if p is None:
            return list(
                text_batches(t, part, a.pilot or (640 if part == "fit" else 512), 8)
            )
        return list(
            image_batches(
                t, m, p, part, a.pilot or (2048 if part == "fit" else 1024), 2, base
            )
        )

    if not (path / "stats.npz").exists():
        bank.apply()
        analyze(bank, nodes, targets, get("fit"), path)
    print("statistics ready", name, time.time() - start)
    if a.stage != "stats":
        from evaluation import evaluate

        evaluate(a, path, bank, targets, get)


if __name__ == "__main__":
    main(args())
