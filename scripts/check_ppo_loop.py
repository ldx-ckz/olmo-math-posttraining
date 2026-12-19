import json

import torch

from check_grpo_loop import fixture
from grpo_loop import rollout
from ppo_loop import train_ppo_windows
from ppo_value import build_value_head
from train_grpo import budgeted


def main():
    torch.set_num_threads(1)

    model, tok, stop, rows = fixture()

    head = build_value_head(model)

    actor = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    params = actor + list(head.parameters())

    opt = torch.optim.AdamW(
        params,
        lr=1e-3,
        weight_decay=0.,
    )

    before = [
        p.detach().clone()
        for p in actor
    ]

    refs = [
        (p, p.detach().clone())
        for name, p in model.named_parameters()
        if ".reference." in name
    ]

    sampled = []

    def source():
        for row in rows:
            group = rollout(
                model,
                tok,
                stop,
                row,
                5,
                2,
                .7,
                6,
            )

            sampled.append(
                group[2]["tokens"]
            )

            yield group

        raise AssertionError(
            "Sampled beyond budget"
        )

    stream = train_ppo_windows(
        model,
        head,
        opt,
        budgeted(source(), 61),
        2,
        .7,
        epochs=2,
    )

    first = next(stream)

    assert len(sampled) == 2

    assert any(
        not torch.equal(p, q)
        for p, q in zip(
            actor,
            before,
            strict=True,
        )
    )

    assert head.weight.norm() > 0

    assert first["updates"][0]["kl"] < 1e-6

    logs = [first, *stream]

    json.dumps(logs, allow_nan=False)

    assert [
        len(w["groups"])
        for w in logs
    ] == [2, 1]

    assert [
        w["step"]
        for w in logs
    ] == [2, 4]

    assert sum(
        w["tokens"] for w in logs
    ) == sum(sampled)

    assert (
        sum(sampled[:-1])
        < 61
        <= sum(sampled)
    )

    assert logs[1]["updates"][0]["kl"] > 0

    for w in logs:
        a, b = w["updates"]

        assert a["ratio_error"] < 1e-5

        assert b["ratio_error"] > 1e-5

        assert a["grad_norm"] > 0

        assert b["grad_norm"] > 0

    assert all(
        opt.state[p]["step"].item() == 4
        for p in params
    )

    assert refs and all(
        torch.equal(p, q)
        and not p.requires_grad
        and p.grad is None
        for p, q in refs
    )

    print(
        "PASS windows=[2, 1] updates=4 tokens=",
        sum(sampled),
    )

    print(
        "PASS PPO replay, actor, critic and frozen reference"
    )


if __name__ == "__main__":
    main()
