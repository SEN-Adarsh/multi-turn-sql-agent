"""Small real-model pilot with all four task strata, followed by a reload check."""

import subprocess
import sys
from pathlib import Path


def main():
    root = Path("runs/pilot")
    root.mkdir(parents=True, exist_ok=True)

    def run(*args):
        print("Running", *args, flush=True)
        subprocess.run([sys.executable, "-m", *map(str, args)], check=True)

    for mode in ("direct", "retry", "free"):
        log = root / (mode + ".jsonl")
        if not log.exists():
            run("sql_agent.evaluate", "--pilot", "--mode", mode, "--out", log)
    adapter = root / "sft" / "step-4"
    if not adapter.exists():
        run("sql_agent.train", "sft", "--steps", "4", "--out", adapter.parent)
    if not (root / "supervised.jsonl").exists():
        run(
            "sql_agent.evaluate",
            "--pilot",
            "--adapter",
            adapter,
            "--out",
            root / "supervised.jsonl",
        )
    rl = root / "grpo" / "step-1"
    if not rl.exists():
        run(
            "sql_agent.train",
            "rl",
            "--adapter",
            adapter,
            "--steps",
            "1",
            "--out",
            rl.parent,
        )
    if not (root / "reinforced.jsonl").exists():
        run(
            "sql_agent.evaluate",
            "--pilot",
            "--adapter",
            rl,
            "--out",
            root / "reinforced.jsonl",
        )
    run(
        "sql_agent.report",
        *(
            root / (p + ".jsonl")
            for p in ("free", "direct", "retry", "supervised", "reinforced")
        ),
        "--out",
        root / "report",
    )


if __name__ == "__main__":
    main()
