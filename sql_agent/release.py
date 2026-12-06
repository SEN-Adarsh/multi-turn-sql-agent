"""Freeze input manifests and produce an offline comparison on the April fixture."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .demo import scripted
from .environment import episode
from .tasks import suite
from .verify import audit


def main():
    root = Path("runs/offline")
    root.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path("configs/experiment.json").read_text())
    splits = {
        s: [config["final_seed"]] for s in ["familiar", "template", "schema", "both"]
    }
    splits.update(dev=[config["dev_seed"]], train=config["train_seeds"], starter=[0])
    manifests = {}
    for split, seeds in splits.items():
        tasks = [t for seed in seeds for t in suite(split, seed)]
        manifests[split] = dict(
            ids=[t.key for t in tasks],
            sha256=hashlib.sha256(
                json.dumps([asdict(t) for t in tasks], sort_keys=True).encode()
            ).hexdigest(),
            schema_families=sorted({t.schema_family for t in tasks}),
            template_families=sorted({t.template_family for t in tasks}),
            intent_pairs=len({t.pair for t in tasks if t.pair}),
        )
    (root / "manifests.json").write_text(json.dumps(manifests, indent=2))
    (root / "audit.json").write_text(json.dumps(audit(), indent=2))
    for name in ["scripted", "always-repeat"]:
        with (root / (name + ".jsonl")).open("w") as out:
            for t in [suite()[8], suite()[9], suite()[1]]:
                policy = (
                    scripted
                    if name == "scripted"
                    else lambda _: scripted(
                        {"question": "repeat purchases", "history": []}
                    )
                )
                out.write(json.dumps(episode(t, policy)) + "\n")


if __name__ == "__main__":
    main()
