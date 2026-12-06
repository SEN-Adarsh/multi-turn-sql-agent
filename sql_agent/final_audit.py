"""Additional, independently specified date, NULL and population counterexamples."""

import json
from dataclasses import replace
from pathlib import Path
from .environment import grade
from .tasks import suite


def main():
    tasks = suite()
    before = "purchased_at < '2025-04-01'"
    inside = "purchased_at >= '2025-04-01' AND purchased_at < '2025-05-01'"
    valid = f"SELECT count(DISTINCT p.customer_id) FROM purchases p WHERE {inside} AND EXISTS (SELECT 1 FROM purchases old WHERE old.customer_id=p.customer_id AND old.{before})"
    witness = {
        "purchases": [
            ("joined", "2025-03-31"),
            ("joined", "2025-04-30"),
            ("only-now", "2025-04-01"),
            ("boundary", "2025-02-28"),
            ("boundary", "2025-05-01"),
            (None, "2025-04-01"),
        ],
        "reactivations": [
            ("joined", "2025-04-30"),
            ("only-now", "2025-04-01"),
            (None, "2025-04-02"),
        ],
    }
    task = replace(tasks[0], witnesses=(witness,))
    examples = {
        "correlated exists": (valid, True),
        "inclusive end": (valid.replace("< '2025-05-01'", "<= '2025-05-01'"), False),
        "no prior purchase": (
            f"SELECT count(DISTINCT customer_id) FROM purchases WHERE {inside}",
            False,
        ),
        "different population": (tasks[1].reference, False),
        "unrelated prior customer": (
            valid.replace("old.customer_id=p.customer_id AND ", ""),
            False,
        ),
    }
    rows = []
    for label, (sql, expected) in examples.items():
        ok, details = grade(task, sql)
        rows.append(
            dict(
                label=label,
                sql=sql,
                expected_accept=expected,
                visible_accept=details[0]["ok"],
                full_accept=ok,
            )
        )
        assert ok == expected, label
    path = Path("runs/offline/final-audit.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
