import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from .environment import episode
from .tasks import suite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["direct", "retry", "free"], default="free")
    parser.add_argument("--adapter")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--split",
        choices=["dev", "familiar", "schema", "template", "both"],
        default="dev",
    )
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--no-questions", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from .model import load, Policy, CFG
    import torch

    torch.manual_seed(42)
    model, tok = load(args.adapter)
    model.eval()
    from .provenance import snapshot

    provenance = snapshot(tok, args.adapter)
    tasks = suite(
        args.split, CFG["dev_seed"] if args.split == "dev" else CFG["final_seed"]
    )[: args.limit]
    if args.pilot:
        if args.split != "dev":
            parser.error("pilot runs use development data")
        tasks = [tasks[i] for i in (0, 4, 8, 9, 13)]
    manifest = hashlib.sha256(
        json.dumps([asdict(t) for t in tasks], sort_keys=True).encode()
    ).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as out:
        for t in tasks:
            policy = Policy(model, tok, args.mode)
            start = time.perf_counter()
            workflow = {
                "direct": ("submit_sql",),
                "retry": ("execute_sql", "submit_sql"),
                "free": (),
            }[args.mode]
            record = episode(
                t,
                policy,
                not args.no_questions,
                max_actions=len(workflow) or 6,
                workflow=workflow,
            )
            record.update(
                policy=args.adapter or args.mode,
                mode=args.mode,
                tokens=policy.tokens,
                seconds=time.perf_counter() - start,
                manifest=manifest,
                config=CFG,
                provenance=provenance,
                hardware=platform.processor(),
                device=str(model.device),
                allow_questions=not args.no_questions,
            )
            out.write(json.dumps(record) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
