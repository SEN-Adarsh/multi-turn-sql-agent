import json
from .environment import act, episode, query
from .tasks import suite


def scripted(state):
    question = state["question"]
    if "came back" in question and not state["history"]:
        return act(
            "ask_user",
            topic="metric meaning",
            question="Do you mean repeat purchasers or customers who reactivated a subscription?",
        )
    meaning = state["history"][-1]["observation"] if state["history"] else question
    if "reactivated" in meaning:
        sql = "SELECT count(DISTINCT customer_id) FROM reactivations WHERE reactivated_at >= '2025-04-01' AND reactivated_at < '2025-05-01'"
    else:
        sql = (
            "SELECT count(DISTINCT customer_id) FROM purchases WHERE purchased_at >= '2025-04-01' AND purchased_at < '2025-05-01' "
            "AND customer_id IN (SELECT customer_id FROM purchases WHERE purchased_at < '2025-04-01')"
        )
    return act("submit_sql", sql=sql)


def main():
    tasks = suite()
    for t in [tasks[8], tasks[9], tasks[1]]:
        print(t.prompt)
        print(
            "Visible counts for repeat purchases and reactivations:",
            [query(t.schema, t.visible, x.reference)[1][0][0] for x in tasks[:2]],
        )
        record = episode(t, scripted)
        print(json.dumps(record["history"], indent=2))
        print(
            "After submission: witness expected and received",
            record["private_grades"][1],
            "Verified:",
            record["success"],
        )


if __name__ == "__main__":
    main()
