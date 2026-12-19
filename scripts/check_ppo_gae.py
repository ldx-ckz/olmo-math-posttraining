import torch

from torch.testing import assert_close

from check_grpo_loop import fixture

from ppo_gae import compute_gae

from ppo_value import (
    actor_critic,
    build_value_head,
)


def check_math():
    scores = torch.tensor(
        [1., 0., 1.],
        requires_grad=True,
    )

    values = torch.tensor([
        [0.2, 0.3, 0.6],
        [0.25, 99., 99.],
        [0.5, 0.25, 99.],
    ], requires_grad=True)

    mask = torch.tensor([
        [True, True, True],
        [True, False, False],
        [True, True, False],
    ])

    adv, ret = compute_gae(
        scores,
        values,
        mask,
        lam=0.5,
    )

    assert_close(
        adv,
        torch.tensor([
            [0.35, 0.5, 0.4],
            [-0.25, 0., 0.],
            [0.125, 0.75, 0.],
        ]),
    )

    assert_close(
        ret,
        torch.tensor([
            [0.55, 0.8, 1.],
            [0., 0., 0.],
            [0.625, 1., 0.],
        ]),
    )

    assert not adv.requires_grad

    assert not ret.requires_grad

    print(
        "PASS GAE, padding and detached targets"
    )

    td, _ = compute_gae(
        scores,
        values,
        mask,
        gamma=0.5,
        lam=0.,
    )

    assert_close(
        td[0],
        torch.tensor([
            -0.05, 0., 0.4,
        ]),
    )

    _, mc = compute_gae(
        scores,
        values,
        mask,
        gamma=0.5,
        lam=1.,
    )

    assert_close(
        mc,
        torch.tensor([
            [0.25, 0.5, 1.],
            [0., 0., 0.],
            [0.5, 1., 0.],
        ]),
    )

    single, target = compute_gae(
        scores[1:2],
        values[1:2, :1],
        mask[1:2, :1],
    )

    assert_close(
        single,
        torch.tensor([[-0.25]]),
    )

    assert_close(
        target,
        torch.zeros(1, 1),
    )

    print(
        "PASS TD(0), discounted returns and T=1"
    )


def check_critic():
    model, _, _, _ = fixture()

    head = build_value_head(model)

    ids = torch.tensor([
        [1, 4, 63, 0, 0],
        [1, 4, 7, 8, 63],
    ])

    lengths = torch.tensor([1, 3])

    scores = torch.tensor([0, 1])

    model.eval()

    with torch.no_grad():
        _, old_values, mask = actor_critic(
            model,
            head,
            ids,
            lengths,
            2,
            0.7,
        )

        adv, ret = compute_gae(
            scores,
            old_values,
            mask,
        )

    assert_close(
        adv,
        torch.tensor([
            [0., 0., 0.],
            [0.9025, 0.95, 1.],
        ]),
    )

    assert_close(ret, adv)

    model.train()

    _, values, _ = actor_critic(
        model,
        head,
        ids,
        lengths,
        2,
        0.7,
    )

    loss = (
        values[mask] - ret[mask]
    ).square().mean()

    assert_close(
        loss,
        torch.tensor(
            (0.9025**2 + 0.95**2 + 1) / 4
        ),
    )

    loss.backward()

    assert_close(
        head.bias.grad,
        torch.tensor([-1.42625]),
    )

    print(
        f"PASS critic loss={loss.item():.6f}"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)

    check_math()

    check_critic()
