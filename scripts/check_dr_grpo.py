from copy import deepcopy

import torch

from torch.testing import assert_close

from check_grpo_loop import fixture

from grpo import (
    group_advantages,
    grpo_loss,
    grpo_policy_loss,
)

from grpo_loop import (
    rollout,
    train_windows,
)


def check_math():
    r = torch.tensor([
        [1, 0, 0, 0],
        [1, 1, 1, 1],
        [0, 0, 0, 0],
    ])

    a = group_advantages(
        r,
        scale_std=False,
    )

    assert_close(
        a[0],
        torch.tensor([
            0.75,
            -0.25,
            -0.25,
            -0.25,
        ]),
    )

    assert a[1:].count_nonzero() == 0

    assert_close(
        group_advantages(r)[0, 0],
        torch.tensor(3.).sqrt(),
    )

    mask = torch.tensor([
        [True, False, False],
        [True, True, True],
    ])

    cur = torch.full(
        (2, 3),
        -1.,
        requires_grad=True,
    )

    old = cur.detach().clone()

    adv = torch.tensor([
        0.5,
        -0.5,
    ])

    ref = old - 0.4

    loss, kl, ratio = grpo_loss(
        cur,
        old,
        ref,
        adv,
        mask,
        0.,
        fixed_length=4,
    )

    assert kl > 0

    assert_close(
        loss,
        torch.tensor(0.125),
    )

    assert_close(
        ratio[mask],
        torch.ones(4),
    )

    loss.backward()

    assert_close(
        cur.grad,
        torch.tensor([
            [-1., 0., 0.],
            [1., 1., 1.],
        ]) / 16,
    )

    r2, _ = grpo_policy_loss(
        cur,
        old,
        adv,
        mask,
    )

    assert_close(
        r2,
        torch.tensor(0.),
    )

    print(
        "PASS centered advantages, "
        "fixed denominator and gradients"
    )


def check_window():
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

    def run(actor, batch):
        params = [
            p for p in actor.parameters()
            if p.requires_grad
        ]

        opt = torch.optim.AdamW(
            params,
            lr=1e-4,
            weight_decay=0.,
        )

        return next(
            train_windows(
                actor,
                opt,
                [(batch, rewards, info)],
                1,
                0.7,
                0.,
                scale_std=False,
                fixed_length=6,
            )
        )

    full = run(model, chunks)

    split = run(other, parts)

    assert full["grad_norm"] > 0

    for key in (
        "loss",
        "grad_norm",
        "kl",
        "entropy",
    ):
        assert_close(
            full[key],
            split[key],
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

    print("PASS R3 full group vs 2+2+1")


if __name__ == "__main__":
    check_math()
    check_window()
