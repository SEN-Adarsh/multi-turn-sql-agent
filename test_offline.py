import json
import sqlite3
import unittest
from sql_agent.demo import scripted
from sql_agent.environment import episode, act, query, grade, parse_action
from sql_agent.tasks import suite
from sql_agent.verify import audit


class Acceptance(unittest.TestCase):
    def test_fenced_action_json(self):
        raw = '```json\n{"action":"submit_sql","args":{"sql":"SELECT 1"}}\n```'
        self.assertEqual(
            parse_action(raw),
            {"action": "submit_sql", "args": {"sql": "SELECT 1"}},
        )

    def test_pairs(self):
        a, b = suite()[8:10]
        views = []
        for t in (a, b):

            def policy(state):
                if not state["history"]:
                    views.append(json.dumps(state))
                return scripted(state)

            run = episode(t, policy)
            self.assertTrue(run["success"])
            self.assertEqual(run["questions"], 1)
            replay = iter(row["raw"] for row in run["history"])
            self.assertEqual(run, episode(t, lambda _: next(replay)))
            other = b if t is a else a
            self.assertTrue(grade(t, other.reference, True)[0])
            self.assertFalse(grade(t, other.reference)[0])
            self.assertNotIn(t.key, views[-1])
        self.assertEqual(*views)
        clean = episode(suite()[1], scripted)
        self.assertTrue(clean["success"])
        self.assertEqual(clean["questions"], 0)

    def test_audit(self):
        report = audit()
        self.assertGreater(report["visible_false_accepts"], 0)
        self.assertEqual(
            (report["private_false_accepts"], report["false_rejects"]), (0, 0)
        )

    def test_boundaries(self):
        t = suite()[0]
        for sql in (
            "DELETE FROM purchases",
            "ATTACH DATABASE ':memory:' AS x",
            "SELECT random()",
            "SELECT 1;SELECT 2",
        ):
            with self.assertRaises(sqlite3.Error):
                query(t.schema, t.visible, sql)
        for raw in [
            "{}",
            "[]",
            "invalid",
            json.dumps({"action": "submit_sql", "args": ["sql"]}),
            act("ask_user", topic="metric meaning", question="Which?"),
            act("execute_sql", sql="SELECT 1"),
        ]:
            run = episode(t, lambda _: raw)
            self.assertEqual(len(run["history"]), 6)
            self.assertFalse(run["success"])
            self.assertLessEqual(run["questions"], 2)
            self.assertLessEqual(run["executions"], 3)

    def test_preview_and_work_limit(self):
        t = suite()[0]
        large = {"purchases": [("c", "2025-04-01")] * 40, "reactivations": []}
        _, rows, truncated = query(
            t.schema, large, "SELECT customer_id FROM purchases", True
        )
        self.assertTrue(truncated)
        self.assertEqual(len(rows), 10)
        with self.assertRaisesRegex(sqlite3.OperationalError, "interrupted"):
            query(
                t.schema,
                large,
                "SELECT count(*) FROM purchases a,purchases b,purchases c,purchases d",
            )
        with self.assertRaises(ValueError):
            query(
                t.schema, large, "SELECT CAST(customer_id AS BLOB) FROM purchases", True
            )

    def test_holdouts(self):
        for split in ("familiar", "schema", "template", "both"):
            for task in suite(split, 100):
                self.assertEqual(
                    query(task.schema, task.visible, task.reference)[1],
                    [(task.expected,)],
                )
                self.assertTrue(grade(task, task.rewrite)[0])
