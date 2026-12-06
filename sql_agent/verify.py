"""Print an independently checked starter-suite verifier audit."""

import json
from .tasks import suite
from .environment import query, grade


def audit():
    results = []
    for t in suite():
        actual = query(t.schema, t.visible, t.reference)[1]
        assert actual == [(t.expected,)], t.key
        wrong_visible = grade(t, t.mutation, True)[0]
        wrong_full = grade(t, t.mutation)[0]
        rewrite_ok = grade(t, t.rewrite)[0]
        results.append(
            dict(
                id=t.key,
                mutation=t.mutation,
                visible_accept=wrong_visible,
                private_accept=wrong_full,
                rewrite_accept=rewrite_ok,
            )
        )
    return dict(
        tasks=len(results),
        unique_mutations=len({r["mutation"] for r in results}),
        visible_false_accepts=sum(r["visible_accept"] for r in results),
        private_false_accepts=sum(r["private_accept"] for r in results),
        false_rejects=sum(not r["rewrite_accept"] for r in results),
        cases=results,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
