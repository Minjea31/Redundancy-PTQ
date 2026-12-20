import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OLD = Path(os.getenv("TINYLLAVA_ROOT", Path.home() / "TinyLLaVA-PruneQuant"))
CACHE = Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
NAMES = {
    "gpt2": "openai-community--gpt2",
    "opt125m": "facebook--opt-125m",
    "smollm2": "HuggingFaceTB--SmolLM2-360M",
    "qwen2_5": "Qwen--Qwen2.5-0.5B",
    "tinyllava": None,
}


def resolve_model(name):
    registry = Path(__file__).resolve().parents[1] / "configs/models/registry.json"
    revision = json.loads(registry.read_text())[name]
    if name == "tinyllava":
        return OLD / "model" / revision
    return CACHE / ("models--" + NAMES[name]) / "snapshots" / revision


def load(name):
    if name == "tinyllava":
        from runtime import load as legacy

        t, m, p, _ = legacy()
        m.config.tokenizer_padding_side = "right"
        m.config.tokenizer_model_max_length = 1536
        return t, m.eval(), p
    path = resolve_model(name)
    t = AutoTokenizer.from_pretrained(path, local_files_only=True)
    m = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.float16
        )
        .cuda()
        .eval()
    )
    return t, m, None


if __name__ == "__main__":
    for name in NAMES:
        try:
            t, m, p = load(name)
            print(
                name,
                sum(x.numel() for x in m.parameters()),
                m.device,
                [
                    len(t.encode(Path("data/" + s + ".txt").read_text())) // 256
                    for s in ("fit", "held", "test")
                ]
                if p is None
                else type(p),
            )
            del m
        except Exception:
            import traceback

            traceback.print_exc()
