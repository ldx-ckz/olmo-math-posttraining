from copy import deepcopy

import torch

from torch.testing import assert_close

from check_grpo_loop import fixture

from grpo import grpo_policy_loss

from grpo_loop import update_window

from grpo_step import DAPO_HIGH


def main():
    old = torch.full(
        (2, 2), 0.4
    ).log()

    cur = torch.tensor([
        [0.6, 0.5],
        [0.2, 0.4],
    ]).log().requires_grad_()

    mask = torch.tensor([
        [True, True],
        [True, False],
    ])

    loss, _ = grpo_policy_loss(
        cur,
        old,
        torch.tensor([1., -1.]),
        mask,
        eps_high=DAPO_HIGH,
        token_mean=True,
    )

    assert_close(
        loss,
        torch.tensor(-1.73 / 3),
    )

    loss.backward()

    assert_close(
        cur.grad,
        torch.tensor([
            [0., -1.25 / 3],
            [0., 0.],
        ]),
    )

    print(
        f"PASS Clip-Higher loss={loss.item():.6f}"
    )

    model, _, _, _ = fixture()

    other = deepcopy(model)

    ids = torch.tensor([
        [1, 4, 7, 0, 0],
        [1, 4, 2, 3, 5],
    ])

    lengths = torch.tensor([1, 3])

    rewards = torch.tensor([1, 0])

    old = torch.full((2, 3), -4.)

    info = {
        "tokens": 4,
    }

    whole = [
        (ids, lengths, old)
    ]

    parts = list(
        zip(
            ids.split(1),
            lengths.split(1),
            old.split(1),
            strict=True,
        )
    )

    def step(actor, chunks):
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
            [(chunks, rewards, info)],
            0.7,
            0.,
            dapo=True,
        )

    full = step(model, whole)

    split = step(other, parts)

    assert full["grad_norm"] > 0

    for key in (
        "loss",
        "kl",
        "entropy",
        "grad_norm",
        "clip_hits",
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

    print("PASS unequal token counts: 1+3")


if __name__ == "__main__":
    main()
