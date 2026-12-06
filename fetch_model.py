"""Fetch the pinned model, checking every range and the upstream LFS SHA256."""

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request

cfg = json.loads(Path("configs/experiment.json").read_text())
base = f"https://huggingface.co/{cfg['model']}/resolve/{cfg['revision']}"
dest = Path(".models/qwen")
dest.mkdir(parents=True, exist_ok=True)


def fetch(url, path, extra=()):
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--retry-all-errors",
            "--max-time",
            "180",
            *extra,
            url,
            "-o",
            str(path),
        ],
        check=True,
    )


meta = json.load(
    urllib.request.urlopen(
        f"https://huggingface.co/api/models/{cfg['model']}/revision/{cfg['revision']}?blobs=true"
    )
)
item = next(f for f in meta["siblings"] if f["rfilename"] == "model.safetensors")
size = item["size"]
step = 16 * 1024 * 1024


def part(start):
    end = min(size, start + step) - 1
    p = dest / f"part-{start}"
    if not p.exists() or p.stat().st_size != end - start + 1:
        fetch(base + f"/model.safetensors?chunk={start}", p, ["-r", f"{start}-{end}"])
    if p.stat().st_size != end - start + 1:
        raise ValueError("incomplete chunk")
    return p


with concurrent.futures.ThreadPoolExecutor(8) as pool:
    digest = hashlib.sha256()
    with (dest / "weights.tmp").open("wb") as out:
        for path in pool.map(part, range(0, size, step)):
            data = path.read_bytes()
            digest.update(data)
            out.write(data)
assert digest.hexdigest() == item["lfs"]["sha256"]
os.replace(dest / "weights.tmp", dest / "model.safetensors")
for asset in meta["siblings"]:
    name = asset["rfilename"]
    if name.endswith((".json", ".txt")) or name == "LICENSE":
        fetch(base + "/" + name, dest / name)
(dest / "revision").write_text(cfg["revision"])
for p in dest.glob("part-*"):
    p.unlink()
