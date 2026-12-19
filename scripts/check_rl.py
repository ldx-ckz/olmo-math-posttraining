import argparse

from copy import deepcopy
from functools import partial

import torch

from peft.tuners.tuners_utils import cast_adapter_dtype

from transformers import StopStringCriteria

from check_grpo_loop import fixture

from eval_base import STOP_STRING

from grpo import (
    group_advantages,
    token_logps,
    gspo_loss,
    reference_kl,
)

from grpo_loop import (
    load_actor,
    rollout,
    update_window,
)

from grpo_reference import (
    freeze_reference,
    reference_logps,
)

from train_ift import load_train_split


def replay(model, ids, lengths, old):
    p = ids.size(1)-old.size(1)

    pos = torch.arange(ids.size(1), device=ids.device)

    attention = (pos < p+lengths[:, None]).long()

    mask = attention[:, p:].bool()

    def score(training, grad):
        model.train(training)

        with torch.set_grad_enabled(grad):
            logits = model(input_ids=ids, attention_mask=attention,
                           use_cache=False).logits

            return token_logps(logits, ids, 0.7)[:, p-1:].detach()

    ref = reference_logps(model, ids, attention, 0.7)[:, p-1:]

    full = score(False, False)
    train = score(True, True)

    return mask, ref, full, train


def error(x, y, mask):
    return (
        (x-y)[mask]
        .expm1()
        .abs()
        .max()
        .item()
    )


def check_pairs(model):
    params = dict(
        model.named_parameters()
    )

    pairs = [
        (
            p,
            params[
                n.replace(
                    ".default.",
                    ".reference.",
                )
            ],
        )
        for n, p in params.items()
        if ".default." in n
    ]

    assert pairs

    for actor, ref in pairs:
        assert actor.requires_grad

        assert not ref.requires_grad

        assert actor.data_ptr() != ref.data_ptr()

        torch.testing.assert_close(
            actor,
            ref,
            rtol=0,
            atol=0,
        )

    print(
        "PASS frozen pairs",
        len(pairs),
        pairs[0][0].dtype,
    )


def check_precision():
    model, _, _, _ = fixture()

    model.delete_adapter("reference")

    model.bfloat16()

    cast_adapter_dtype(
        model,
        "default",
    )

    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.000123)

    freeze_reference(model)

    check_pairs(model)


def check_cpu():
    torch.set_num_threads(1)

    model, tok, stop, rows = fixture()

    chunks, _, _ = rollout(
        model,
        tok,
        stop,
        rows[0],
        4,
        2,
        0.7,
        limit=6,
    )

    for ids, lengths, old in chunks:
        mask, ref, full, train = replay(
            model,
            ids,
            lengths,
            old,
        )

        for score in (ref, full, train):
            assert error(
                score, old, mask
            ) < 1e-5

    print("PASS CPU replay")

    ids = torch.tensor([
        [1, 4, 7, 0, 0],
        [1, 4, 2, 3, 5],
        [1, 4, 6, 8, 0],
        [1, 4, 3, 9, 0],
    ])

    lengths = torch.tensor([
        1, 3, 2, 2,
    ])

    rewards = torch.tensor([
        1, 0, 1, 0,
    ])

    mask, _, _, current = replay(
        model,
        ids,
        lengths,
        torch.zeros(4, 3),
    )

    factors = torch.tensor([
        1.25, 0.5, 1., 1.,
    ])

    shifted = current - factors.log()[:, None]

    cases = {
        "R2": (
            0.04,
            {},
            4,
            -0.1,
        ),
        "R3": (
            0.,
            dict(
                scale_std=False,
                fixed_length=256,
            ),
            4,
            0.6 / 1024,
        ),
        "R4": (
            0.,
            dict(dapo=True),
            3,
            1.15 / 8,
        ),
        "R5": (
            0.,
            dict(policy="gspo"),
            2,
            -0.000175,
        ),
        "R6": (
            0.,
            dict(
                policy="rloo",
                scale_std=False,
            ),
            0,
            None,
        ),
    }

    def run(old, micro):
        actor = deepcopy(model)

        params = [
            p for p in actor.parameters()
            if p.requires_grad
        ]

        opt = torch.optim.SGD(
            params,
            lr=1e-4,
        )

        chunks = list(zip(
            ids.split(micro),
            lengths.split(micro),
            old.split(micro),
        ))

        window = [
            (
                chunks,
                rewards,
                {"tokens": 8},
            )
        ]

        stats = update_window(
            actor,
            opt,
            window,
            0.7,
            beta,
            **kwargs,
        )

        grad = torch.cat([
            p.grad.flatten()
            for p in params
        ])

        return stats, grad

    close = partial(
        torch.testing.assert_close,
        atol=1e-5,
        rtol=1e-4,
    )

    for name, config in cases.items():
        beta, kwargs, hits, expected = config

        base, g0 = run(current, 4)

        full, g1 = run(shifted, 4)

        split, g2 = run(shifted, 1)

        assert base["clip_hits"] == 0

        assert base["ratio_error"] < 1e-5

        assert (
            full["clip_hits"]
            == split["clip_hits"]
            == hits
        )

        assert full["grad_norm"] > 0

        close(g1, g2)

        close(
            full["grad_norm"],
            split["grad_norm"],
        )

        close(
            full["loss"],
            split["loss"],
        )

        if name == "R6":
            logp = current.masked_fill(
                ~mask, 0
            ).sum(1)

            expected = (
                logp[1]
                + logp[3]
                - logp[0]
                - logp[2]
            ).item() / 6

            close(full["loss"], expected)

            close(g0, g1)

            close(
                base["loss"],
                full["loss"],
            )

        else:
            close(full["loss"], expected)

        print(
            f"PASS {name} "
            f"hits={hits} "
            f"loss={full['loss']:.6f}"
        )


def check_i1(root):
    model, tok, _ = load_actor(root)

    check_pairs(model)

    stop = StopStringCriteria(
        tok,
        [STOP_STRING],
    )

    rows, _ = load_train_split(None)

    row = next(
        x for x in rows
        if x["id"] == "gsm8k-train-00071"
    )

    torch.manual_seed(42)

    chunks, rewards, info = rollout(
        model,
        tok,
        stop,
        row,
        4,
        1,
        0.7,
    )

    print(info)

    advantages = group_advantages(
        rewards[None]
    )[0]

    for (ids, lengths, old), a in zip(
        chunks,
        advantages,
        strict=True,
    ):
        mask, ref, full, train = replay(
            model,
            ids,
            lengths,
            old,
        )

        _, ratio, hits = gspo_loss(
            train,
            old,
            a[None],
            mask,
        )

        kl = reference_kl(
            train,
            ref,
            mask,
        )

        print(
            f"full_old={error(full, old, mask):.6f} "
            f"train_full={error(train, full, mask):.6f} "
            f"train_old={error(train, old, mask):.6f} "
            f"kl={kl.item():.8g} "
            f"seq={ratio.item():.7f} "
            f"hits={hits}"
        )

        assert torch.isfinite(
            train[mask]
        ).all()

        torch.testing.assert_close(
            full[mask],
            ref[mask],
            atol=1e-5,
            rtol=0,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--ift-root")

    root = parser.parse_args().ift_root

    if root:
        check_i1(root)
    else:
        check_precision()
        check_cpu()
