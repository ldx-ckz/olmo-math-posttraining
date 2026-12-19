import torch

from torch.testing import assert_close

from grpo import (
    group_advantages,
    rloo_loss,
)


def main():
    rewards = torch.tensor([
        [1, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
    ])

    a = group_advantages(
        rewards,
        leave_one_out=True,
    )

    assert_close(
        a[0],
        torch.tensor([1., -0.5, -0.5]),
    )

    assert_close(
        a[1:],
        torch.zeros(2, 3),
    )

    cur = torch.tensor([
        [-1., -9.],
        [-2., -2.],
        [-2., -8.],
    ], requires_grad=True)

    mask = torch.tensor([
        [True, False],
        [True, True],
        [True, False],
    ])

    loss = rloo_loss(
        cur,
        a[0],
        mask,
    )

    assert_close(
        loss,
        torch.tensor(-2 / 3),
    )

    loss.backward()

    assert_close(
        cur.grad,
        torch.tensor([
            [-1 / 3, 0.],
            [1 / 6, 1 / 6],
            [1 / 6, 0.],
        ]),
    )

    print(
        f"PASS RLOO loss={loss.item():.6f}"
    )


if __name__ == "__main__":
    main()
