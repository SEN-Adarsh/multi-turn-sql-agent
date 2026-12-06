"""Dependency-free SVG plot plus paired task differences and example transcripts."""

import html
import json
from collections import defaultdict


def write_comparison(root, groups):
    base = next(iter(groups))
    by_id = {name: {r["id"]: r for r in rows} for name, rows in groups.items()}
    diffs = []
    examples = []
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="%d">'
        % (70 + 48 * len(groups)),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="12" y="26">Verified success and observed interaction cost</text>',
    ]
    for i, (name, rows) in enumerate(groups.items()):
        count = sum(r["success"] for r in rows)
        y = 54 + 48 * i
        svg.extend(
            [
                f'<text x="12" y="{y}">{html.escape(name)}</text>',
                f'<rect x="180" y="{y - 14}" width="{300 * count / len(rows)}" height="18" fill="#27796b"/>',
                f'<text x="500" y="{y}">{count}/{len(rows)} solved, {sum(r["questions"] for r in rows)} user turns</text>',
            ]
        )
        if name == base:
            continue
        families = defaultdict(list)
        for row in rows:
            other = by_id[base][row["id"]]
            families[(row["schema_family"], row["template_family"])].append(
                int(row["success"]) - int(other["success"])
            )
            if row["success"] != other["success"] and len(examples) < 3:
                examples.append({base: other, name: row})
        for family, values in families.items():
            diffs.append(
                dict(
                    baseline=base,
                    policy=name,
                    family=family,
                    tasks=len(values),
                    wins=values.count(1),
                    losses=values.count(-1),
                    paired_difference=sum(values) / len(values),
                )
            )
    (root / "paired.json").write_text(json.dumps(diffs, indent=2))
    (root / "examples.json").write_text(json.dumps(examples, indent=2))
    (root / "success.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf8")
