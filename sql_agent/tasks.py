"""Synthetic fixtures and private task specifications. Policies never receive Task."""

from dataclasses import dataclass
from datetime import date
from random import Random


@dataclass(frozen=True)
class Task:
    key: str
    prompt: str
    schema: dict
    visible: dict
    witnesses: tuple
    reference: str
    expected: int
    stratum: str
    glossary: dict
    preference: str
    pair: str
    draft_ok: bool | None
    rewrite: str
    mutation: str
    schema_family: str
    template_family: str


def suite(split="starter", seed=0):
    # Holdouts are assigned at the relational structure and intent levels.
    held_schema = split in ("schema", "both")
    held_template = split in ("template", "both")
    final = split in {"schema", "template", "both", "familiar"}
    year = 2025 if split == "starter" else 2010 + seed % 40
    month = 4 if split == "starter" else 1 + (seed // 40) % 11
    start = date(year, month, 1).isoformat()
    end = date(year, month + 1, 1).isoformat()
    period = date(year, month, 1).strftime("%B %Y")
    salt = dict(
        train=100, dev=200, familiar=300, schema=400, template=500, both=600
    ).get(split, 0)
    rng = Random(seed * 10000 + salt)
    schema = {
        "purchases": ("customer_id", "purchased_at"),
        "reactivations": ("customer_id", "reactivated_at"),
    }
    events = {
        "purchases": [
            ("A", f"{year - 1}-12-01"),
            ("A", start),
            ("A", start),
            ("B", start),
            ("D", f"{year - 1}-12-01"),
            ("D", end),
        ],
        "reactivations": [("C", start)],
    }

    def population(extra):
        data = {k: list(v) for k, v in events.items()}
        if extra:
            data["reactivations"] += [
                ("C", start),
                ("E", start),
                (None, start),
                ("D", end),
            ]
            if extra > 1:
                data["purchases"] += [
                    ("W", f"{year - 1}-11-20"),
                    ("W", start),
                    ("W", start),
                    ("X", end),
                ]
                data["reactivations"] += [("Y", end), ("E", start)]
            for i in range(extra - 1):
                person = f"customer{rng.randrange(1000000)}_{i}"
                data["purchases"] += [(person, start), (person, end)]
        if held_schema:
            people = sorted({v for rows in data.values() for v, _ in rows if v})
            keys = {p: str(i) for i, p in enumerate(people)}
            return {
                "customer_directory": list((k, v) for v, k in keys.items()),
                "activity_log": [
                    (keys.get(p), t, d) for t, rows in data.items() for p, d in rows
                ],
            }
        return data

    visible = population(0)
    witnesses = (
        population(1),
        population(2 + rng.randrange(5)),
        {k: [] for k in visible},
    )
    if held_schema:
        schema = {
            "customer_directory": ("id", "customer_id"),
            "activity_log": ("owner", "kind", "event_date"),
        }

    def source(table):
        if held_schema:
            return f"(SELECT customer_id,event_date AS d FROM activity_log JOIN customer_directory ON id=owner WHERE kind='{table}')"
        return f"(SELECT customer_id,{schema[table][1]} AS d FROM {table})"

    p, r = source("purchases"), source("reactivations")
    window = f"d >= '{start}' AND d < '{end}'"
    pools = [
        f"SELECT customer_id FROM {p} WHERE {window} AND customer_id IN (SELECT customer_id FROM {p} WHERE d < '{start}')",
        f"SELECT customer_id FROM {r} WHERE {window}",
        f"SELECT customer_id FROM {p} WHERE {window}",
        f"SELECT customer_id FROM {p} WHERE d < '{start}'",
    ]
    terms = [
        f"bought before {period} and again in {period}",
        f"reactivated a subscription in {period}",
        f"made a purchase in {period}",
        f"made a purchase before {period}",
    ]
    if held_template:
        pools = [
            f"SELECT customer_id FROM ({q}) GROUP BY customer_id HAVING count(*) >= 2"
            for q in pools
        ]
        terms = [s + " and had at least two qualifying rows" for s in terms]
    tasks = []
    for stratum in ("specified", "glossary", "preference", "repair"):
        for i, (q, term) in enumerate(zip(pools, terms)):
            ref = f"SELECT count(DISTINCT customer_id) FROM ({q})"
            rewrite = f"SELECT count(*) FROM (SELECT DISTINCT customer_id FROM ({q}) WHERE customer_id IS NOT NULL)"
            wrong = f"SELECT count(customer_id) FROM ({q})"
            if i == 3:
                wrong = f"SELECT count(DISTINCT customer_id) FROM ({p}) WHERE d <= '{start}'"
            expected = ([1, 0, 1, 0] if held_template else [1, 1, 2, 2])[i]
            key = f"{split}-{seed}-{stratum}-{i}"
            glossary, pref, pair, clean = {}, "", "", None
            prompt = f"Count distinct customers who {term}."
            if stratum == "glossary":
                glossary = {"active cohort": term}
                prompt = f"How many distinct customers are in our active cohort for {period}?"
            elif stratum == "preference":
                pref = term
                pair = f"{split}-{seed}-{i // 2}"
                prompt = (
                    f"How many customers came back in {period}?"
                    if i < 2
                    else f"How many customers count toward our purchase population for {period}?"
                )
            elif stratum == "repair":
                clean = i == 2
                draft = (
                    ref
                    if clean
                    else (
                        wrong
                        if i != 1
                        else ref.replace("DISTINCT customer_id", "DISTINCT subscriber")
                    )
                )
                prompt += f" Review this draft and submit the correct query: {draft}"
            if final and stratum == "specified":
                prompt = f"Give a single customer headcount for people who {term}. Count each person once."
            if final and stratum == "glossary":
                prompt = f"For {period}, report the customer headcount under the active cohort definition."
            tasks.append(
                Task(
                    key,
                    prompt,
                    schema,
                    visible,
                    witnesses,
                    ref,
                    expected,
                    stratum,
                    glossary,
                    pref,
                    pair,
                    clean,
                    rewrite,
                    wrong,
                    "directory-log" if held_schema else "parallel-events",
                    "repeated-rows" if held_template else "distinct-population",
                )
            )
    return tasks
