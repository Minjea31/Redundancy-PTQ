"""Row-major symmetric RTN. Eight unsigned offset codes occupy exactly b bytes."""

import json

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers.pytorch_utils import Conv1D


def encode(x, b):
    if b not in (3, 4):
        raise ValueError(b)
    f = x.flatten()
    f = nn.functional.pad(f, (0, (-f.numel()) % 128)).view(-1, 128).float()
    q = (1 << (b - 1)) - 1
    s = f.abs().amax(1, keepdim=True).half()
    codes = (
        ((f / s.float().clamp_min(1e-12) * q).round().clamp(-q, q) + q)
        .byte()
        .view(-1, 8)
    )
    # One byte per bit plane, little-endian lane order.
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    packed = torch.stack(
        [(((codes >> j) & 1) << shifts).sum(1, dtype=torch.uint8) for j in range(b)], 1
    )
    return packed, s


def decode(p, s, shape):
    b = p.size(1)
    shifts = torch.arange(8, device=p.device, dtype=torch.uint8)
    codes = sum((((p[:, j, None] >> shifts) & 1) << j) for j in range(b))
    q = (1 << (b - 1)) - 1
    return (
        ((codes.view(-1, 128).float() - q) * s.float() / q)
        .half()
        .flatten()[: shape.numel()]
        .view(shape)
    )


def chunks(x, b):
    # Chunk size aligned to full groups, including large tied vocabularies.
    pieces = [encode(t, b) for t in x.contiguous().view(-1).split(4194304)]
    return tuple(torch.cat(a) for a in zip(*pieces))


def restore(p, s, shape):
    return torch.cat(
        [
            decode(a, c, torch.Size([c.numel() * 128]))
            for a, c in zip(p.split(4194304 // 8), s.split(4194304 // 128))
        ]
    )[: shape.numel()].view(shape)


class Bank:
    def __init__(self, model, protected=False):
        self.model = model
        self.params = dict(model.named_parameters())
        self.trans = {
            n + ".weight" for n, m in model.named_modules() if isinstance(m, Conv1D)
        }
        self.raw = {n: p.detach().cpu().clone() for n, p in self.params.items()}
        self.q = {}
        self.fixed = {
            n
            for n, w in self.params.items()
            if protected
            and (
                w.ndim != 2
                or isinstance(model.get_submodule(n.rsplit(".", 1)[0]), nn.Embedding)
                or n.startswith("lm_head.")
            )
        }
        self.current = dict.fromkeys(self.params, 16)
        self.count = sum(p.numel() for p in self.params.values())

    def matrix(self, n):
        x = self.raw[n].cuda()
        return x.t().contiguous() if n in self.trans else x

    def packed(self, n, b):
        if (n, b) not in self.q:
            self.q[n, b] = tuple(t.cpu() for t in chunks(self.matrix(n), b))
        return self.q[n, b]

    def value(self, n, b):
        if b == 16:
            return self.raw[n].cuda()
        shape = self.params[n].shape
        flipped = n in self.trans
        p, s = self.packed(n, b)
        x = restore(p.cuda(), s.cuda(), shape[::-1] if flipped else shape)
        return x.t() if flipped else x

    def apply(self, low=(), base=4):
        for n, p in self.params.items():
            b = 16 if n in self.fixed else (3 if n in low else base)
            if self.current[n] != b:
                p.copy_(self.value(n, b))
                self.current[n] = b

    def size(self):
        return sum(
            p.numel() * 2
            if self.current[n] == 16
            else ((p.numel() + 127) // 128) * (16 * self.current[n] + 2)
            for n, p in self.params.items()
        )

    def save(self, path):
        state = {}
        for n, b in self.current.items():
            if b == 16:
                state[n] = self.raw[n]
            else:
                state[n + ".planes"], state[n + ".max"] = self.packed(n, b)
        tmp = path.with_suffix(".partial")
        save_file(
            state,
            str(tmp),
            metadata={"format": "plane128-v1", "layout": json.dumps(self.current)},
        )
        reload_weights(self.model, tmp, verify=True)
        tmp.replace(path)
        return path.stat().st_size


@torch.no_grad()
def reload_weights(model, path, verify=False):
    """Load into the corresponding architecture with its original tied parameters."""
    state = load_file(str(path))
    for n, w in model.named_parameters():
        if n in state:
            out = state.pop(n).to(w.device)
        else:
            p, s = state.pop(n + ".planes"), state.pop(n + ".max")
            flip = isinstance(
                model.get_submodule(n.rsplit(".", 1)[0]), Conv1D
            ) and n.endswith(".weight")
            out = restore(
                p.to(w.device), s.to(w.device), w.shape[::-1] if flip else w.shape
            )
            if flip:
                out = out.t()
        if verify and not torch.equal(out.to(w.dtype), w):
            raise ValueError(n)
        w.copy_(out)
    if state:
        raise ValueError("unexpected tensors")
