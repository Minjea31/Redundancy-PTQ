"""Independent greedy generation, resuming at question boundaries."""

import json
from pathlib import Path

import torch
from runtime import batch_inputs
from test_inference import score

from evaluation import apply
from models import OLD, load
from packing import Bank
from study import args, write


@torch.inference_mode()
def run(a):
    name = "tinyllava"
    path = (
        Path("results")
        / name
        / (f"pilot{a.pilot}" if a.pilot else "full")
        / "projection"
    )
    t, m, p = load(name)
    m.config.tokenizer_padding_side = "left"
    m.config.tokenizer_model_max_length = 2048
    t.padding_side = "left"
    t.pad_token = t.unk_token
    bank = Bank(m)
    selection = json.loads((path / "selection.json").read_text())
    for label in ["B1", "B6_50_2026", "B9_50_2026", "B0", "B2"]:
        policy = selection["plans"][label]
        apply(bank, selection["targets"], policy)
        for task, questions, root in [
            ("scienceqa", "questions_test_image.jsonl", "images/test"),
            ("pope", "questions.jsonl", "val2014"),
        ]:
            folder = OLD / "data/eval" / task
            rows = [
                json.loads(line)
                for line in (folder / questions).read_text().splitlines()
            ]
            if a.pilot:
                rows = rows[: a.pilot]
            f = path / f"{task}_{label}.jsonl"
            prev = (
                [json.loads(line) for line in f.read_text().splitlines()]
                if f.exists()
                else []
            )
            if [r["question_id"] for r in prev] != [
                r["question_id"] for r in rows[: len(prev)]
            ]:
                raise ValueError("changed evaluation order")
            with f.open("a") as output:
                for i in range(len(prev), len(rows), 2):
                    sub = rows[i : i + 2]
                    ids, images, mask, lens = batch_inputs(
                        t,
                        m,
                        p,
                        [folder / root / r["image"] for r in sub],
                        [r["text"] for r in sub],
                    )
                    if max(lens) + 32 > 2048:
                        raise ValueError("context exceeded")
                    tokens = m.generate(
                        ids,
                        images=images,
                        attention_mask=mask,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=32,
                        use_cache=True,
                        pad_token_id=t.pad_token_id,
                        eos_token_id=t.eos_token_id,
                    )
                    for row, pred in zip(
                        sub, t.batch_decode(tokens, skip_special_tokens=True)
                    ):
                        item = dict(row, question=row["text"], text=pred.strip())
                        output.write(json.dumps(item) + "\n")
                        prev.append(item)
                    output.flush()
                    if i % 100 == 0:
                        print(task, label, i, len(rows))
            assert len(prev) == len(rows)
            write(f.with_suffix(".json"), score(prev, task))


if __name__ == "__main__":
    run(args())
