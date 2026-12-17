import torch
from torch.testing import assert_close

from grpo import (
    group_advantages,
    response_mask,
    token_logps,
    grpo_policy_loss,
)


def main():
    rewards = torch.tensor([
        [1, 0],
        [1, 1],
        [0, 0],
    ])

    adv = group_advantages(rewards)

    assert_close(
        adv,
        torch.tensor([
            [1., -1.],
            [0., 0.],
            [0., 0.],
        ]),
    )

    print("PASS group advantages")

    ids = torch.tensor([
        [2, 1, 2, 0, 0],
        [2, 1, 0, 0, 0],
    ])

    mask = response_mask(
        ids,
        torch.tensor([2, 2]),
        torch.tensor([2, 1]),
    )

    assert_close(
        mask,
        torch.tensor([
            [False, True, True, False],
            [False, True, False, False],
        ]),
    )

    weights = torch.tensor([
        [1., 1., 1.],
        [1., 1., 2.],
        [3., 1., 1.],
        [1., 1., 1.],
        [1., 1., 1.],
    ])

    logits = weights.log().repeat(2, 1, 1).requires_grad_()

    cur = token_logps(logits, ids)

    assert_close(
        cur[mask].exp(),
        torch.tensor([0.5, 0.6, 0.25]),
    )

    print("PASS response mask and next-token log-probs")

    a = adv[0]

    old = cur.detach().clone().requires_grad_()

    loss, ratio = grpo_policy_loss(cur, old, a, mask)

    assert_close(ratio[mask], torch.ones(3))

    assert_close(loss, torch.tensor(0.))

    loss.backward()

    assert old.grad is None

    assert logits.grad[0, 1, 2] < 0
    assert logits.grad[1, 1, 0] > 0

    assert logits.grad[:, :-1][~mask].count_nonzero() == 0

    print("PASS ratio=1, zero loss, nonzero policy gradient")

    changed = cur.detach().masked_fill(~mask, 1000.)

    padded_loss, _ = grpo_policy_loss(
        changed, old, a, mask
    )

    assert_close(padded_loss, loss.detach())

    print("PASS prompt and padding invariance")

    old = torch.full((2, 2), 0.4).log()

    cur = torch.tensor([
        [0.6, 0.2],
        [0.2, 0.6],
    ]).log().requires_grad_()

    loss, ratio = grpo_policy_loss(
        cur,
        old,
        a,
        torch.ones_like(cur, dtype=torch.bool),
    )

    assert_close(
        ratio,
        torch.tensor([
            [1.5, 0.5],
            [0.5, 1.5],
        ]),
    )

    assert_close(loss, torch.tensor(0.15))

    loss.backward()

    assert_close(
        cur.grad,
        torch.tensor([
            [0., -0.125],
            [0., 0.375],
        ]),
    )

    print(f"PASS signed clipping, loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
