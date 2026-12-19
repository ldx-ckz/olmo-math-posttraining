import torch

from torch.testing import assert_close

from check_grpo_loop import fixture

from grpo import token_logps

from ppo_value import (
    actor_critic,
    build_value_head,
    state_values,
)


def check_alignment():
    head = torch.nn.Linear(
        1,
        1,
        bias=False,
    )

    with torch.no_grad():
        head.weight.fill_(1.)

    hidden = torch.arange(
        10,
        dtype=torch.bfloat16,
    ).reshape(2, 5, 1)

    mask = torch.tensor([
        [True, False, False],
        [True, True, True],
    ])

    values = state_values(
        head,
        hidden,
        2,
        mask,
    )

    assert_close(
        values,
        torch.tensor([
            [1., 0., 0.],
            [6., 7., 8.],
        ]),
    )

    print("PASS alignment and padding")


def check_model():
    model, _, _, _ = fixture()

    head = build_value_head(model)

    ids = torch.tensor([
        [1, 4, 63, 0, 0],
        [1, 4, 7, 8, 63],
    ])

    lengths = torch.tensor([1, 3])

    p = 2

    model.train()

    logps, values, mask = actor_critic(
        model,
        head,
        ids,
        lengths,
        p,
        0.7,
    )

    assert (
        logps.shape
        == values.shape
        == mask.shape
        == (2, 3)
    )

    assert logps.requires_grad

    assert values.requires_grad

    assert_close(
        mask,
        torch.tensor([
            [True, False, False],
            [True, True, True],
        ]),
    )

    assert_close(
        values,
        torch.zeros(2, 3),
    )

    assert_close(
        logps[~mask],
        torch.zeros(2),
    )

    with torch.no_grad():
        logits = model(
            input_ids=ids,
            attention_mask=ids.ne(0).long(),
            use_cache=False,
        ).logits

        expected = token_logps(
            logits,
            ids,
            0.7,
        )[:, p - 1:]

        assert_close(
            logps[mask],
            expected[mask],
        )

    target = torch.tensor([
        [1., 0., 0.],
        [0., 0., 0.],
    ])

    loss = (
        values[mask] - target[mask]
    ).square().mean()

    assert_close(
        loss,
        torch.tensor(0.25),
    )

    loss.backward()

    assert_close(
        head.bias.grad,
        torch.tensor([-0.5]),
    )

    assert head.weight.grad.norm() > 0

    print(
        f"PASS actor logps and value loss={loss.item():.6f}"
    )

    opt = torch.optim.SGD(
        head.parameters(),
        lr=0.01,
    )

    opt.step()

    opt.zero_grad(set_to_none=True)

    model.zero_grad(set_to_none=True)

    _, updated, mask = actor_critic(
        model,
        head,
        ids,
        lengths,
        p,
        0.7,
    )

    assert updated[0, 0] > 0

    assert_close(
        updated[0, 0],
        updated[1, 0],
    )

    assert_close(
        updated[~mask],
        torch.zeros(2),
    )

    second = (
        updated[mask] - target[mask]
    ).square().mean()

    second.backward()

    assert any(
        ".default." in name
        and param.grad is not None
        and param.grad.norm() > 0
        for name, param in model.named_parameters()
    )

    assert all(
        param.grad is None
        for name, param in model.named_parameters()
        if ".reference." in name
    )

    print(
        "PASS shared LoRA gradients and frozen reference"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)

    check_alignment()

    check_model()
