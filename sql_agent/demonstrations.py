"""Export verified training-only action targets and their public inputs."""

import hashlib
import json
from pathlib import Path
from .train import demonstration
from .tasks import suite
from .model import CFG


def main():
    out = Path("runs/training-data")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "demonstrations.jsonl"
    n = 0
    with dest.open("w", encoding="utf8") as f:
        for seed in CFG["train_seeds"]:
            for t in suite("train", seed):
                actions = demonstration(t)
                f.write(json.dumps(dict(id=t.key, turns=actions)) + "\n")
                n += 1
    print(
        f"{n} verified demonstrations; SHA256 {hashlib.sha256(dest.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    main()
