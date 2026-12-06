"""Freeze model-independent BIRD-Interact Lite eligibility before evaluation."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("public_jsonl", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    records = [
        json.loads(line)
        for line in a.public_jsonl.read_text(encoding="utf8").splitlines()
    ]
    chosen, excluded, seen = [], {}, set()
    for r in sorted(records, key=lambda r: r["instance_id"]):
        key = r["instance_id"]
        if r["category"] != "Query" or r["preprocess_sql"] or r["clean_up_sqls"]:
            excluded[key] = "requires setup, cleanup, or a non-query operation"
        elif r["selected_database"] in seen:
            excluded[key] = "one primary question per database"
        else:
            chosen.append(key)
            seen.add(r["selected_database"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            dict(
                benchmark_revision="451fe2c3518ee1cf908d8139e2913483bd519381",
                data_revision="f7881a9c2b9630cc4fc13b0c39279740b0a2fd87",
                dialect="PostgreSQL",
                protocol="c-Interact primary question",
                ids=chosen,
                exclusions=excluded,
                source_sha256=hashlib.sha256(a.public_jsonl.read_bytes()).hexdigest(),
                eligible_with_native_tests=sum(
                    bool(r["test_cases"]) for r in records if r["instance_id"] in chosen
                ),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
