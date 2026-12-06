"""Re-execute logged public actions and compare the complete transcript and grade."""

import argparse
import json
from pathlib import Path
from .tasks import suite
from .environment import episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    count = 0
    for line in args.log.read_text().splitlines():
        row = json.loads(line)
        split, seed, _, _ = row["id"].split("-")
        task = next(t for t in suite(split, int(seed)) if t.key == row["id"])
        actions = iter(r["raw"] for r in row["history"])
        flow = {"direct": ("submit_sql",), "retry": ("execute_sql", "submit_sql")}.get(
            row.get("mode"), ()
        )
        replay = episode(
            task,
            lambda _: next(actions),
            allow_questions=row.get("allow_questions", True),
            max_actions=len(flow) or 6,
            workflow=flow,
        )
        for key in (
            "history",
            "stop",
            "success",
            "private_grades",
            "questions",
            "executions",
        ):
            if json.loads(json.dumps(replay[key])) != row[key]:
                raise ValueError(f"{row['id']}: mismatch in {key}")
        count += 1
    print(f"Replayed {count} episodes")


if __name__ == "__main__":
    main()
