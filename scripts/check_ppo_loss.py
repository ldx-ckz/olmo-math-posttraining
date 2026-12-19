import math

import torch

from torch.testing import assert_close

from ppo_loss import (
    normalize_advantages,
    ppo_loss,
)


def check_window():
    mask = torch.tensor([
        [True, False, False],
        [True, True, True],
    ])

    y = torch.tensor([
        [1., 99., 99.],
        [0., 1., 0.],
    ])

    a = torch.cat(
        normalize_advantages(
            zip(y.split(1), mask.split(1))
        )
    )

    assert_close(
        a,
        torch.tensor([
            [1., 0., 0.],
            [-1., 1., -1.],
        ]),
    )

    same, = normalize_advantages([
        (torch.ones_like(y), mask)
    ])

    assert_close(same, torch.zeros_like(y))

    p = torch.tensor([
        [.6, .5, .5],
        [.2, .4, .4],
    ])

    cur = p.log().masked_fill(
        ~mask, 1000
    ).requires_grad_()

    old = torch.full_like(
        p, .4
    ).log().requires_grad_()

    v = torch.tensor([
        [.6, 99., 99.],
        [0., .1, 0.],
    ], requires_grad=True)

    v0 = torch.zeros_like(
        v, requires_grad=True
    )

    z = torch.stack([p, 1 - p], -1).log()

    args = (
        cur,
        old,
        cur.detach(),
        v,
        v0,
        a,
        y,
        mask,
        z,
    )

    loss, s = ppo_loss(*args, 1.)

    for key, expected in dict(
        actor=-.1,
        critic=.18125,
        actor_clip=.5,
        value_clip=.25,
        kl=0.,
    ).items():
        assert_close(
            s[key],
            torch.tensor(expected),
        )

    assert_close(
        loss,
        torch.tensor(-.009375),
    )

    loss.backward()

    assert old.grad is None
    assert v0.grad is None

    assert_close(
        cur.grad,
        torch.tensor([
            [0., 0., 0.],
            [0., -.25, .25],
        ]),
    )

    assert_close(
        v.grad,
        torch.tensor([
            [0., 0., 0.],
            [0., -.1125, 0.],
        ]),
    )

    expected = cur.grad, v.grad

    cur.grad = v.grad = None

    for i, n in enumerate([1, 3]):
        part, _ = ppo_loss(
            *(x[i:i+1, :n] for x in args),
            1.,
        )

        (part * (n / 4)).backward()

    assert_close(
        (cur.grad, v.grad),
        expected,
    )

    print(
        "PASS window, clipping, padding and microbatches"
    )


def check_regularizers():
    z = torch.tensor(
        [[[math.log(3.), 0.]]],
        requires_grad=True,
    )

    cur = z.log_softmax(-1)[..., 0]

    ref = torch.tensor(
        [[math.log(.375)]],
        requires_grad=True,
    )

    x = torch.zeros_like(cur)

    mask = torch.ones_like(
        cur,
        dtype=torch.bool,
    )

    args = (
        cur,
        cur.detach(),
        ref,
        x,
        x,
        x,
        x,
        mask,
        z,
    )

    loss, s = ppo_loss(
        *args,
        1.,
        beta=1.,
    )

    assert_close(
        s["kl"],
        torch.tensor(math.log(2.) - .5),
    )

    loss.backward(retain_graph=True)

    assert_close(
        z.grad,
        torch.tensor([[[.125, -.125]]]),
    )

    assert ref.grad is None

    z.grad = None

    loss, s = ppo_loss(
        *args,
        1.,
        ent_coef=1.,
    )

    assert_close(loss, -s["entropy"])

    loss.backward()

    g = .1875 * math.log(3.)

    assert_close(
        z.grad,
        torch.tensor([[[g, -g]]]),
    )

    print("PASS KL and entropy gradients")


if __name__ == "__main__":
    torch.set_num_threads(1)

    check_window()
    check_regularizers()
