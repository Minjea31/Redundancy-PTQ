"""Predefined policies and matched-budget comparisons, with per-example caches."""

import math
import time

import numpy as np
import torch

from allocation import choose
from metrics import bootstrap, similarity, spearman
from overlap import diversify, tail_overlap
from study import forward, write
from svcca import svcca


def policies(z, stage):
    out = {}
    details = {}
    N, L = z["kl"].shape
    for name in ("weight_cos", "error_cos"):
        if not np.allclose(z[name], z[name].T, atol=1e-6):
            raise ValueError("invalid Gram")
        z[name] = (z[name] + z[name].T) / 2

    def add(label, base, sel):
        out[label] = dict(base=base, layers=sorted(sel))

    add("B0", 16, [])
    add("B1", 4, [])
    add("B2", 3, [])
    for seed in [2026] if stage == "main" else [2026, 2027, 2028]:
        size = min(L, 1024 if "vision" in z else 512)
        idx = np.random.default_rng(seed).permutation(L)[:size]
        sim = similarity(z["x"][:, idx], seed)
        kl = z["kl"][:, idx].mean(1)
        act = z["act"][:, idx].mean(1)

        def select(method, k, mat=None, alpha=0.5, rand=seed):
            return choose(
                method,
                sim["cosine"] if mat is None else mat,
                kl,
                z["weight"],
                act,
                k,
                rand,
                alpha,
            )

        if stage == "all" and size >= 4:
            cc, ranks = svcca(z["x"][:, idx])
            k = (N + 1) // 2
            add(f"svcca_50_{seed}", 4, select("B9", k, cc))
            add(f"overlap_50_{seed}", 4, diversify(z["kl"][:, idx], k))
        maxcos = (sim["cosine"] - np.eye(N) * 3).max(1)
        rho = spearman(maxcos, kl)
        details[str(seed)] = dict(
            indices=idx,
            kl=kl,
            activation=act,
            **sim,
            rho=rho if np.isfinite(rho) else None,
        )
        if stage == "all" and size >= 4:
            details[str(seed)].update(
                svcca=cc, svcca_rank=ranks, tail_overlap=tail_overlap(z["kl"][:, idx])
            )
        for pct in [50] if stage == "main" else [50, 25, 75]:
            k = int(N * pct / 100 + 0.5)
            for method in (
                ["B6", "B9"]
                if stage == "main"
                else ["B6", "B9", "B4", "B5", "B7", "B8"]
            ):
                add(f"{method}_{pct}_{seed}", 4, select(method, k))
            if seed == 2026 and stage == "all":
                for r in range(2026, 2031):
                    add(f"B3_{pct}_{r}", 4, select("B3", k, rand=r))
            if pct == 50 and stage == "all" and seed == 2026:
                for a in [0, 0.25, 0.75, 1]:
                    add(f"alpha_{a}", 4, select("B9", k, alpha=a))
                for key in [
                    "cka",
                    "shuffled",
                    "svd",
                    "weight_cos",
                    "error_cos",
                    "null",
                ]:
                    add(
                        "metric_" + key,
                        4,
                        select("B9", k, sim[key] if key in sim else z[key]),
                    )
                if "vision" in z:
                    vision = similarity(z["vision"][:, idx], seed)["cosine"]
                    details[str(seed)]["vision_cosine"] = vision
                    add("metric_vision", 4, select("B9", k, vision))
                for n in (64, 128, 256, 512):
                    if n > size:
                        continue
                    ix = idx[:n]
                    mat = similarity(z["x"][:, ix], seed)["cosine"]
                    add(
                        f"cal_{n}",
                        4,
                        choose(
                            "B9",
                            mat,
                            z["kl"][:, ix].mean(1),
                            z["weight"],
                            z["act"][:, ix].mean(1),
                            k,
                        ),
                    )
                i, j = np.indices((N, N))
                for tag, mask in [
                    ("adjacent", abs(i - j) == 1),
                    ("far", abs(i - j) > 1),
                ]:
                    masked = np.where(mask, sim["cosine"], -1.0)
                    add(tag, 4, select("B9", k, masked))
                    for which, sign in [("high", 1), ("low", -1)]:
                        pair = np.unravel_index(
                            np.argmax(np.where(mask, sign * sim["cosine"], -np.inf)),
                            mask.shape,
                        )
                        for part, sel in [
                            ("a", pair[:1]),
                            ("b", pair[1:]),
                            ("both", pair),
                        ]:
                            add(f"pair_{tag}_{which}_{part}", 4, list(map(int, sel)))
    return out, details


def key(policy):
    return str(policy["base"]) + "-" + "-".join(map(str, policy["layers"]))


def apply(bank, targets, policy):
    bank.apply({n for i in policy["layers"] for n in targets[i]}, policy["base"])


def score(bank, batches, path):
    if not path.exists():
        loss = torch.cat([forward(bank.model, b) for b in batches]).numpy()
        if not np.isfinite(loss).all():
            raise ValueError("nonfinite loss")
        temp = path.with_suffix(".tmp.npy")
        np.save(temp, loss)
        temp.replace(path)
    return np.load(path)


def evaluate(a, path, bank, targets, get):
    z = dict(np.load(path / "stats.npz"))
    plans, details = policies(z, a.stage)
    metadata = dict(
        plans=plans,
        targets=targets,
        statistics=details,
        source_dtype="float16",
        scale_dtype="float16",
        compute_dtype=str(next(bank.model.parameters()).dtype),
        feature="output projection",
        group_size=128,
    )
    if a.name == "tinyllava":
        assert all(n.startswith("model.layers.") for group in targets for n in group)
    write(path / "selection.json", metadata)
    results = {}
    primary = ["B0", "B1", "B6_50_2026", "B9_50_2026", "B2"]
    # Cache each identical bit vector once. Never reuse embeddings across base precisions.
    for part in ["held"] if a.name == "tinyllava" else ["held", "test"]:
        rows = {}
        batches = None
        prev = None
        for label in primary[:-1] + sorted(set(plans) - set(primary)) + ["B2"]:
            if (
                part == "test"
                and label not in primary
                and not label.startswith(("B9_50_", "B6_50_"))
            ):
                continue
            policy = plans[label]
            tag = key(policy)
            f = path / (part + "_" + tag + ".npy")
            b = policy["base"]
            save = (
                part == "held"
                and label in ("B1", "B9_50_2026")
                and a.scope == "projection"
            )
            file = path / (label + ".safetensors")
            if not f.exists() or (save and not file.exists()):
                apply(bank, targets, policy)
                if save and not file.exists():
                    bank.save(file)
                if not f.exists() and (
                    batches is None or (a.name == "tinyllava" and prev != b)
                ):
                    batches = None
                    batches = get(part, b)
                    prev = b
            start = time.monotonic()
            loss = score(bank, batches, f)
            nll = loss[:, 0].sum() / loss[:, 1].sum()
            rows[label] = loss
            low = {n for i in policy["layers"] for n in targets[i]}
            payload = sum(
                p.numel() * 2
                if b == 16 or n in bank.fixed
                else ((p.numel() + 127) // 128) * (16 * (3 if n in low else b) + 2)
                for n, p in bank.params.items()
            )
            r = dict(
                ppl=math.exp(nll),
                nll=nll,
                examples=len(loss),
                tokens=int(loss[:, 1].sum()),
                payload=payload,
                bits=payload * 8 / bank.count,
                policy=tag,
            )
            if save:
                r.update(
                    file_bytes=file.stat().st_size,
                    file_bits=file.stat().st_size * 8 / bank.count,
                )
            if label.startswith(("B9_", "svcca_50_", "overlap_50_")):
                ref = rows["B6_" + label.split("_", 1)[1]]
                assert np.array_equal(loss[:, 1], ref[:, 1])
                r.update(
                    ci=bootstrap(loss[:, 0] - ref[:, 0], loss[:, 1]),
                    relative_change=np.expm1(
                        (loss[:, 0] - ref[:, 0]).sum() / loss[:, 1].sum()
                    ),
                )
            results.setdefault(part, {})[label] = r
            write(path / "scores.json", results)
            print(part, label, round(r["ppl"], 4), round(time.monotonic() - start, 2))
        batches = None
    print("completed", a.name, a.scope, a.stage)
