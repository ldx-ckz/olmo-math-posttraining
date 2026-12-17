from copy import deepcopy

import torch

from torch.testing import assert_close

from check_grpo_loop import fixture

from grpo_loop import (
    rollout,
    update_window,
)

from train_grpo import budgeted


def main():
    model, tok, stop, rows = fixture()

    other = deepcopy(model)

    chunks, rewards, info = rollout(
        model,
        tok,
        stop,
        rows[0],
        5,
        5,
        0.7,
        6,
    )

    assert info["kind"] == "mixed"

    ids, lengths, old = chunks[0]

    parts = list(
        zip(
            ids.split(2),
            lengths.split(2),
            old.split(2),
            strict=True,
        )
    )

    def step(actor, batch):
        params = [
            p for p in actor.parameters()
            if p.requires_grad
        ]

        opt = torch.optim.AdamW(
            params,
            lr=1e-4,
            weight_decay=0.,
        )

        return update_window(
            actor,
            opt,
            [(batch, rewards, info)],
            0.7,
            0.04,
        )

    a = step(model, chunks)

    b = step(other, parts)

    for key in (
        "loss",
        "kl",
        "entropy",
        "grad_norm",
    ):
        assert_close(
            a[key],
            b[key],
            atol=1e-5,
            rtol=1e-4,
        )

    for p, q in zip(
        model.parameters(),
        other.parameters(),
        strict=True,
    ):
        if p.requires_grad:
            assert_close(
                p.grad,
                q.grad,
                atol=1e-5,
                rtol=1e-4,
            )

    seen = []

    def source():
        for size in (30, 29, 21):
            seen.append(size)

            yield None, None, {
                "tokens": size,
            }

    totals = [
        group[2]["tokens"]
        for group in budgeted(source(), 50)
    ]

    assert seen == totals == [30, 29]

    print(
        "PASS gradients 5 vs 2+2+1, "
        "budget=50 actual=59"
    )


if __name__ == "__main__":
    main()
