import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    pairs = defaultdict(list)
    for r in rows:
        if r["pair"]:
            pairs[r["pair"]].append(r["success"])
    ok = sum(r["success"] for r in rows)

    def fraction(values):
        return f"{sum(values)}/{len(values)}"

    return {
        "solved": fraction([r["success"] for r in rows]),
        "pairs solved": fraction([all(v) for v in pairs.values() if len(v) == 2]),
        "obtained preference": fraction(
            [
                any(
                    isinstance(t.get("observation"), str)
                    and t["observation"] != "no additional preference"
                    and '"ask_user"' in t["raw"]
                    for t in r["history"]
                )
                for r in rows
                if r["stratum"] == "preference"
            ]
        ),
        "unnecessary questions": fraction(
            [r["questions"] > 0 for r in rows if r["stratum"] == "specified"]
        ),
        "repairs": fraction([r["success"] for r in rows if r["draft_ok"] is False]),
        "clean drafts lost": fraction(
            [not r["success"] for r in rows if r["draft_ok"] is True]
        ),
        "user turns": sum(r["questions"] for r in rows),
        "tokens": sum(r.get("tokens", 0) for r in rows),
        "seconds": round(sum(r.get("seconds", 0) for r in rows), 2),
        "tokens/solve": round(sum(r.get("tokens", 0) for r in rows) / ok, 1)
        if ok
        else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lines = ["# Recorded episode results", ""]
    reports = {}
    groups = {}
    ids = None
    for path in a.logs:
        rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        keys = [r["id"] for r in rows]
        if (
            not rows
            or len(keys) != len(set(keys))
            or ids is not None
            and set(ids) != set(keys)
        ):
            raise ValueError(
                "comparison requires the same nonempty set of unique tasks"
            )
        ids = keys
        groups[path.stem] = rows
        result = summarize(rows)
        reports[path.stem] = result
        if len(reports) == 1:
            lines += [
                "| Policy | " + " | ".join(result) + " |",
                "|" + "---|" * (len(result) + 1),
            ]
        lines.append(
            "| "
            + path.stem
            + " | "
            + " | ".join(str(v) for v in result.values())
            + " |"
        )
    from .figures import write_comparison

    write_comparison(a.out, groups)
    (a.out / "results.md").write_text("\n".join(lines) + "\n")
    (a.out / "metrics.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
