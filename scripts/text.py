import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

dest = Path("data")
dest.mkdir(exist_ok=True)
meta = {}
for split in ("validation", "test"):
    (path,) = (
        Path(os.getenv("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        / "datasets--Salesforce--wikitext/snapshots"
    ).glob(
        "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
        + split
        + "*.parquet"
    )
    rows = pq.read_table(path)["text"].to_pylist()
    splits = (
        {"test": rows}
        if split == "test"
        else {
            "fit": rows[: int(0.67 * len(rows))],
            "held": rows[int(0.67 * len(rows)) :],
        }
    )
    for name, lines in splits.items():
        data = "\n\n".join(lines).encode()
        (dest / (name + ".txt")).write_bytes(data)
        meta[name] = dict(
            source=str(path), rows=len(lines), sha256=hashlib.sha256(data).hexdigest()
        )
(dest / "text.json").write_text(json.dumps(meta, indent=2))
