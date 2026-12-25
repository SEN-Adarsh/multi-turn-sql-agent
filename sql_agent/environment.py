import json
import re
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path


def query(schema, data, sql, preview=False):
    if not isinstance(sql, str) or len(sql) > 8192:
        raise ValueError("SQL length limit")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "fixture.db")
        db = sqlite3.connect(path)
        try:
            for table, columns in schema.items():
                db.execute(
                    f"CREATE TABLE {table} ({','.join(c + ' TEXT' for c in columns)})"
                )
                db.executemany(
                    f"INSERT INTO {table} VALUES ({','.join('?' for _ in columns)})",
                    data[table],
                )
            db.commit()
        finally:
            db.close()
        db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        cursor = db.cursor()
        try:

            def authorize(op, first, second, *_):
                allowed = (
                    op == sqlite3.SQLITE_SELECT
                    or op == sqlite3.SQLITE_READ
                    and first in schema
                    or op == sqlite3.SQLITE_FUNCTION
                    and second
                    in {
                        "count",
                        "sum",
                        "min",
                        "max",
                        "avg",
                        "lower",
                        "upper",
                        "coalesce",
                        "abs",
                        "round",
                        "substr",
                    }
                )
                return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

            db.set_authorizer(authorize)
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 32768)
            db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 32)
            ticks = 0

            def progress():
                nonlocal ticks
                ticks += 1
                return ticks > 2000

            db.set_progress_handler(progress, 100)
            cursor.execute(sql)
            if cursor.description is None:
                raise ValueError("expected result columns")
            limit = 10 if preview else 1000
            rows = cursor.fetchmany(limit + 1)
            if len(rows) > limit and not preview:
                raise ValueError("result limit")
            if any(isinstance(value, bytes) for row in rows for value in row):
                raise ValueError("binary result unsupported")
            truncated = len(rows) > limit
            if preview:
                truncated |= any(
                    isinstance(v, str) and len(v) > 128 for row in rows for v in row
                )
                rows = [
                    tuple(v[:128] if isinstance(v, str) else v for v in row)
                    for row in rows
                ]
            return [c[0][:64] for c in cursor.description], rows[:limit], truncated
        finally:
            cursor.close()
            db.close()


def grade(task, sql, visible_only=False):
    details = []
    for data in (task.visible,) + (() if visible_only else task.witnesses):
        expected = query(task.schema, data, task.reference)[1]
        try:
            _, rows, _ = query(task.schema, data, sql)
            ok = Counter(rows) == Counter(expected) and all(
                type(x) is int for row in rows for x in row
            )
            details.append(dict(ok=ok, expected=expected, actual=rows[:10]))
        except (sqlite3.Error, ValueError) as e:
            details.append(dict(ok=False, error=str(e)))
    return all(item["ok"] for item in details), details


TOOLS = {
    "ask_user": ["topic", "question"],
    "lookup_definition": ["term"],
    "inspect_schema": ["table"],
    "execute_sql": ["sql"],
    "submit_sql": ["sql"],
}
TOPICS = ["metric meaning", "time window", "population", "units"]
SYSTEM = (
    'Return exactly one JSON object per turn, e.g. {"action":"inspect_schema","args":{"table":"purchases"}}. Use SQLite. '
    "Tools and required string args: "
    + json.dumps(TOOLS)
    + ". Clarification topics: "
    + json.dumps(TOPICS)
)


def episode(
    task, policy, allow_questions=True, visible_only=False, max_actions=6, workflow=()
):
    public = dict(
        question=task.prompt, tables=task.schema, glossary=list(task.glossary)
    )
    history, diagnostics = [], []
    questions = executions = 0
    success = False
    stop = "action budget"
    for index in range(max_actions):
        state = dict(
            **public,
            history=history.copy(),
            remaining=dict(
                actions=max_actions - index,
                questions=(2 if allow_questions else 0) - questions,
                executions=3 - executions,
            ),
        )
        raw = policy(state)
        turn = {"raw": raw}
        history.append(turn)
        try:
            action = parse_action(raw)
            name, args = action["action"], action["args"]
            if (
                set(action) != {"action", "args"}
                or not isinstance(args, dict)
                or set(args) != set(TOOLS[name])
                or not all(isinstance(v, str) and v.strip() for v in args.values())
            ):
                raise ValueError("invalid action arguments")
            if workflow and name != workflow[index]:
                raise ValueError("workflow requires " + workflow[index])
            if name == "submit_sql":
                success, diagnostics = grade(task, args["sql"], visible_only)
                stop = "submitted"
                break
            if name == "inspect_schema":
                obs = task.schema[args["table"]]
            elif name == "lookup_definition":
                obs = task.glossary.get(args["term"], "no definition available")
            elif name == "ask_user":
                if (
                    questions >= (2 if allow_questions else 0)
                    or args["topic"] not in TOPICS
                ):
                    raise ValueError("question unavailable")
                questions += 1
                topic = (
                    "population"
                    if "purchase population" in task.prompt
                    else "metric meaning"
                )
                obs = (
                    task.preference
                    if task.preference and args["topic"] == topic
                    else "no additional preference"
                )
            else:
                if executions >= 3:
                    raise ValueError("execution budget exhausted")
                executions += 1
                cols, rows, truncated = query(
                    task.schema, task.visible, args["sql"], True
                )
                obs = dict(columns=cols, rows=rows, truncated=truncated)
            turn["observation"] = obs
        except (KeyError, TypeError, ValueError, sqlite3.Error) as e:
            turn["observation"] = {"error": str(e)[:200]}
    return dict(
        id=task.key,
        question=task.prompt,
        history=history,
        stop=stop,
        success=success,
        private_grades=diagnostics,
        questions=questions,
        executions=executions,
        stratum=task.stratum,
        pair=task.pair,
        draft_ok=task.draft_ok,
        schema_family=task.schema_family,
        template_family=task.template_family,
    )


def act(name, **args):
    return json.dumps(dict(action=name, args=args))


def parse_action(raw):
    """Parse a JSON action, including the Markdown fences chat models often add."""
    if not isinstance(raw, str):
        raise ValueError("action must be text")
    text = raw.strip()
    if text.startswith("```"):
        match = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL
        )
        if match is None:
            raise ValueError("malformed JSON code fence")
        text = match.group(1).strip()
    return json.loads(text)

