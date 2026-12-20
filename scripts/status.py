"""Read the current state without touching CUDA or the experiment queue."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
for name in ["gpt2", "opt125m", "smollm2", "qwen2_5", "tinyllava"]:
    p = root / name / "full/projection"
    state = "partial" if any(p.glob("layer*.npz")) else "no layer cache yet"
    if (p / "stats.npz").exists():
        state = "calibrated"
    result = p / "scores.json"
    if result.exists():
        scores = json.loads(result.read_text())
        rows = scores.get("held" if name == "tinyllava" else "test", {})
        state = f"{len(scores.get('held', {}))} validation, {len(rows)} primary split"
        if "B9_50_2026" in rows:
            state += f"   B9 vs B6 {100 * rows['B9_50_2026']['relative_change']:+.2f}%"
    print(f"{name:12} {len(list(p.glob('layer*.npz'))):2} layers   {state}")
log = root / "suite.log"
if log.exists():
    print("\n".join(log.read_text().splitlines()[-6:]))
for proc in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        cmd = proc.read_bytes().split(b"\0")
        if (
            any(
                token in (b"src/study.py", b"src/tasks.py", b"src/benchmark.py")
                for token in cmd
            )
            and (proc.parent / "cwd").resolve() == root.parent
        ):
            print(
                "Active", proc.parent.name, b" ".join(cmd[1:]).decode(errors="replace")
            )
    except OSError:
        continue
