import torch

from torch.testing import assert_close

from grpo import gspo_loss


def main():
    old = torch.full(
        (4, 2),
        -2.0,
        requires_grad=True,
    )

    factors = torch.tensor([
        [1.5, 1.5],
        [0.5, 7.0],
        [2.0, 0.5],
        [1.0, 7.0],
    ])

    cur = (
        old.detach() + factors.log()
    ).requires_grad_()

    mask = torch.tensor([
        [True, True],
        [True, False],
        [True, True],
        [True, False],
    ])

    a = torch.tensor([
        1., -1., 1., -1.
    ])

    loss, ratio, hits = gspo_loss(
        cur, old, a, mask
    )

    assert_close(
        ratio,
        torch.tensor([1.5, 0.5, 1., 1.]),
    )

    assert hits == 2

    assert_close(
        loss,
        torch.tensor(-0.000175),
        atol=1e-7,
        rtol=0,
    )

    loss.backward()

    assert_close(
        cur.grad,
        torch.tensor([
            [0., 0.],
            [0., 0.],
            [-0.125, -0.125],
            [0.25, 0.],
        ]),
    )

    assert old.grad is None

    _, same, count = gspo_loss(
        old, old, a, mask
    )

    assert_close(same, torch.ones(4))

    assert count == 0

    print(
        f"PASS GSPO loss={loss.item():.6f} hits={hits}"
    )


if __name__ == "__main__":
    main()
