"""Run development, select SFT on dev, then evaluate frozen arms on paired tasks."""

import argparse
import json
import subprocess
import sys
import time
import hashlib
from pathlib import Path


def run(module, *args):
    subprocess.run(
        [sys.executable, "-m", "sql_agent." + module, *map(str, args)], check=True
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sft-steps", type=int, default=256)
    p.add_argument("--rl-steps", type=int, default=64)
    p.add_argument("--limit", type=int, default=16)
    a = p.parse_args()
    root = a.out
    root.mkdir(parents=True, exist_ok=True)
    settings = root / "settings.json"
    resolved = dict(sft_steps=a.sft_steps, rl_steps=a.rl_steps, limit=a.limit)
    cfg = Path(__file__).resolve().parents[1] / "configs/experiment.json"
    resolved["config_sha256"] = hashlib.sha256(cfg.read_bytes()).hexdigest()
    resolved["source_sha256"] = hashlib.sha256(
        b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py")))
    ).hexdigest()
    if settings.exists() and json.loads(settings.read_text()) != resolved:
        raise ValueError("settings differ; use a new run directory")
    settings.write_text(json.dumps(resolved, indent=2))

    def evaluate(split, name, mode="free", adapter=None, extra=()):
        final = root / split / (name + ".jsonl")
        if final.exists():
            rows = [json.loads(s) for s in final.read_text().splitlines()]
            assert len(rows) == min(16, a.limit)
            return final
        tmp = final.with_suffix(".partial")
        if tmp.exists():
            tmp.rename(tmp.with_suffix(".interrupted-" + str(time.time_ns())))
        run(
            "evaluate",
            "--mode",
            mode,
            "--split",
            split,
            "--limit",
            a.limit,
            "--out",
            tmp,
            *(() if adapter is None else ("--adapter", adapter)),
            *extra,
        )
        tmp.replace(final)
        return final

    def train(stage, name, steps, adapter=None, extra=()):
        dest = root / "adapters" / name
        last = dest / f"step-{steps}"
        if not (last / "state.pt").exists():
            opts = ["--resume"] if (dest / "latest").exists() else []
            if dest.exists() and not opts:
                dest.rename(
                    dest.with_name(dest.name + "-interrupted-" + str(time.time_ns()))
                )
            run(
                "train",
                stage,
                "--out",
                dest,
                "--steps",
                steps,
                *opts,
                *(() if adapter is None else ("--adapter", adapter)),
                *extra,
            )
        return last

    for mode in ("direct", "retry", "free"):
        evaluate("dev", mode, mode)
    last = train("sft", "sft", a.sft_steps)
    candidates = sorted(
        last.parent.glob("step-*"), key=lambda d: int(d.name.split("-")[1])
    )

    def dev_score(path):
        log = evaluate("dev", "sft-" + path.name, adapter=path)
        return sum(json.loads(s)["success"] for s in log.read_text().splitlines())

    sft = max(candidates, key=dev_score)
    rl = train("rl", "grpo", a.rl_steps, sft)

    # Match additional supervised compute using the observed mean SFT step cost.
    def durations(folder):
        return [
            json.loads(s)["seconds"]
            for s in (folder / "metrics.jsonl").read_text().splitlines()
        ]

    sft_times = durations(last.parent)
    matched = max(
        1, round(sum(durations(rl.parent)) / (sum(sft_times) / len(sft_times)))
    )
    more = train("sft", "continued", matched, sft)
    weak = train("rl", "visible-grpo", a.rl_steps, sft, ("--visible-reward",))
    for split in ("familiar", "schema", "template", "both"):
        logs = [evaluate(split, m, m) for m in ("free", "direct", "retry")]
        for name, adapter in (
            ("sft", sft),
            ("grpo", rl),
            ("continued", more),
            ("visible-grpo", weak),
        ):
            logs.append(evaluate(split, name, adapter=adapter))
        logs.append(
            evaluate(split, "grpo-no-questions", adapter=rl, extra=("--no-questions",))
        )
        run("report", *logs, "--out", root / split / "report")


if __name__ == "__main__":
    main()
