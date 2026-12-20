"""Build disjoint stratified image pools without modifying the legacy manifests."""

import copy
import json
import random
from pathlib import Path

from common import ROOT, iter_array, sha256
from PIL import Image
from prepare_calibration import image_path
from tinyllava import conversation as conv
from tinyllava.arguments import DataArguments
from tinyllava.data.process import preprocess, preprocess_multimodal
from transformers import AutoTokenizer

conv.default_conversation = conv.conv_templates["v1"]
args = DataArguments(is_multimodal=True)
args.mm_use_im_start_end = False
tok = AutoTokenizer.from_pretrained(
    ROOT / "model/TinyLLaVA-1.5B", local_files_only=True, use_fast=False
)
tok.pad_token = tok.unk_token
tok.model_max_length = 2048
rng = random.Random(2026)
used = {
    sha256(p)
    for d in ["pope/val2014", "scienceqa/images/test"]
    for p in (ROOT / "data/eval" / d).rglob("*")
    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
}
pools = []
for source, file in [
    ("llava_sft", "llava_sft_coco1024.json"),
    ("llava", "blip_laion_cc_sbu_558k.json"),
    ("sharegpt4v", "share-captioner_coco_lcs_sam_1246k_1107.json"),
]:
    reservoir = []
    n = 0
    for row in iter_array(ROOT / "data/train/annotations" / file):
        if (
            source == "sharegpt4v"
            and "llava" not in row["image"]
            and "laion" not in row["image"]
        ):
            continue
        n += 1
        if n <= 5000:
            reservoir.append(row)
        else:
            j = rng.randrange(n)
            if j < 5000:
                reservoir[j] = row
    print(source, n)
    rng.shuffle(reservoir)
    pool = []
    for row in reservoir:
        path = image_path(row["image"], source)
        if not path:
            continue
        digest = sha256(path)
        if digest in used:
            continue
        data = preprocess(
            preprocess_multimodal(copy.deepcopy([row["conversations"]]), args),
            tok,
            has_image=True,
        )
        ids, labels = data["input_ids"][0], data["labels"][0]
        if (
            int((ids == -200).sum()) != 1
            or len(ids) > 808
            or not labels[1:].ne(-100).any()
        ):
            continue
        try:
            with Image.open(path) as im:
                im.verify()
        except OSError:
            continue
        used.add(digest)
        pool.append(
            dict(
                id=source + ":" + str(row["id"]),
                image=str(path.relative_to(ROOT)),
                source=source,
                image_sha256=digest,
                input_ids=ids.tolist(),
                labels=labels.tolist(),
            )
        )
        if len(pool) == 1600:
            break
    print(source, len(pool))
    assert len(pool) > 100
    pools.append(pool)
samples = []
while len(samples) < 3072:
    for pool in pools:
        if pool and len(samples) < 3072:
            samples.append(pool.pop())
    if not any(pools) and len(samples) < 3072:
        raise RuntimeError("Not enough images")
rng.shuffle(samples)
for part, rows in [("fit", samples[:2048]), ("held", samples[2048:])]:
    Path("data/images_" + part + ".json").write_text(json.dumps(rows))
