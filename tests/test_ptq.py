import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers.pytorch_utils import Conv1D

from evaluation import policies
from packing import Bank, decode, encode, reload_weights


class PTQ(unittest.TestCase):
    def test_code_range_tail_zeros(self):
        for bits in (3, 4):
            q = 2 ** (bits - 1) - 1
            x = torch.cat([torch.zeros(128), torch.arange(-q, q + 1)]).half()
            p, s = encode(x, bits)
            self.assertEqual(p.numel(), 32 * bits)
            self.assertTrue(torch.equal(decode(p, s, x.shape), x))

    def test_independent(self):
        for bits in (3, 4):
            x = torch.randn(4, 128).half()
            q = 2 ** (bits - 1) - 1
            scale = x.float().abs().amax(1, keepdim=True)
            expected = ((x.float() / scale * q).round() * scale / q).half()
            self.assertTrue(torch.equal(expected, decode(*encode(x, bits), x.shape)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA needed")
    @torch.inference_mode()
    def test_reload_tied_conv(self):
        m = torch.nn.Module()
        m.c = Conv1D(13, 32)
        m.e = torch.nn.Embedding(100, 32)
        m.lm_head = torch.nn.Linear(32, 100, bias=False)
        m.lm_head.weight = m.e.weight
        m.cuda().half()
        m.lm_head.weight = m.e.weight
        bank = Bank(m)
        bank.apply({"c.weight"})
        ref = m.c.weight.clone()
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "test.safetensors"
            bank.save(f)
            bank.apply(base=16)
            reload_weights(m, f)
            self.assertTrue(torch.equal(ref, m.c.weight))
            self.assertIs(m.e.weight, m.lm_head.weight)

    def test_budget(self):
        rng = np.random.default_rng(100)
        z = dict(
            weight_cos=np.eye(6),
            error_cos=np.eye(6),
            x=rng.normal(size=(6, 32, 12)),
            kl=rng.random((6, 32)),
            act=rng.random((6, 32)),
            weight=rng.random(6),
        )
        plans, _ = policies(z, "main")
        self.assertEqual(len(plans["B9_50_2026"]["layers"]), 3)
        self.assertEqual(len(plans["B6_50_2026"]["layers"]), 3)

    def test_image_exclusion(self):
        import json

        if not Path("data/images_fit.json").exists():
            self.skipTest("image data unavailable")
        items = [
            json.loads(Path("data/images_" + s + ".json").read_text())
            for s in ["fit", "held"]
        ]
        self.assertEqual([len(x) for x in items], [2048, 1024])
        self.assertEqual(
            len(set(i["image_sha256"] for part in items for i in part)), 3072
        )


class ExploratoryPolicyTests(unittest.TestCase):
    def test_extensions_preserve_primary(self):
        rng = np.random.default_rng(23)
        z = dict(
            weight_cos=np.eye(6),
            error_cos=np.eye(6),
            svd=np.eye(6),
            null=np.eye(6),
            x=rng.normal(size=(6, 32, 12)),
            kl=rng.random((6, 32)),
            act=rng.random((6, 32)),
            weight=rng.random(6),
        )
        base, _ = policies(z, "main")
        extended, _ = policies(z, "all")
        for name, plan in base.items():
            self.assertEqual(extended[name], plan)
        for method in ["overlap", "svcca"]:
            for seed in (2026, 2027, 2028):
                self.assertEqual(len(set(extended[f"{method}_50_{seed}"]["layers"])), 3)
