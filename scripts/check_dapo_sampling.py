from collections import Counter
from io import StringIO

from train_grpo import select_groups


def main():
    rows = [
        ("all_correct", [1, 1], 10),
        ("mixed", [1, 0], 20),
        ("all_wrong", [0, 0], 15),
        ("mixed", [0, 1], 12),
        ("all_wrong", [0, 0], 8),
        ("mixed", [1, 0], 30),
    ]

    def run(budget, dynamic):
        counts = Counter()

        log = StringIO()

        source = (
            (
                None,
                None,
                {
                    "id": i,
                    "kind": k,
                    "rewards": r,
                    "tokens": t,
                    "truncated": 0,
                },
            )
            for i, (k, r, t) in enumerate(rows)
        )

        kept = list(
            select_groups(
                source,
                budget,
                dynamic,
                counts,
                log,
            )
        )

        assert (
            len(log.getvalue().splitlines())
            == counts["questions"]
        )

        return [
            g[2]["id"]
            for g in kept
        ], counts

    ids, c = run(60, True)

    assert ids == [1, 3]

    assert c["tokens"] == 65

    assert c["questions"] == 5

    assert c["correct"] == 4

    assert c["mixed"] == 2

    assert run(10, True)[0] == []

    assert run(30, True)[0] == [1]

    assert run(60, False)[0] == list(range(5))

    print(
        "PASS generated=65 used=32 discarded=33"
    )


if __name__ == "__main__":
    main()
