import argparse
import json
from pathlib import Path

import torch
from transformers import (
    Olmo2Config,
    Olmo2ForCausalLM,
    StopStringCriteria,
    StoppingCriteriaList,
)

from eval_base import (
    STOP_STRING,
    TrackStops,
    build_prompt,
    describe_generation,
)

from grpo import response_mask, token_logps

from rollout_rft import compute_reward, load_rollout_model

from train_ift import load_train_split


@torch.no_grad()
def sample_group(model, prompt, stop, temperature, limit, g=2):
    model.eval()

    x = prompt.repeat(g, 1)

    p = x.size(1)
    eos = model.config.eos_token_id
    tracker = TrackStops(stop, eos, p, x)

    out = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=True,
        temperature=temperature,
        top_k=0,
        top_p=1.0,
        num_beams=1,
        max_new_tokens=limit,
        use_cache=True,
        eos_token_id=eos,
        pad_token_id=model.config.pad_token_id,
        stopping_criteria=StoppingCriteriaList([tracker]),
        return_dict_in_generate=True,
        output_scores=True,
    )

    ids = out.sequences

    y = ids[:, p:]
    assert len(out.scores) == y.size(1)
    lengths = tracker.lengths.masked_fill(
        tracker.lengths == 0,
        y.size(1)
    )

    old = torch.stack([
        scores.float()
        .log_softmax(-1)
        .gather(1, y[:, t:t+1])
        .squeeze(1)
        for t, scores in enumerate(out.scores)
    ], dim=1)
    return ids, lengths, old


@torch.no_grad()
def check_replay(model, prompt, stop, temperature, limit):
    ids, lengths, old = sample_group(
        model, prompt, stop, temperature, limit
    )
    p = prompt.size(1)
    pos = torch.arange(
        ids.size(1), device=ids.device
    )

    attention = pos < (p+lengths[:, None])
    full_mask = response_mask(
        ids,
        torch.full_like(lengths, p),
        lengths
    )
    mask = full_mask[:, p-1:]

    logits = model(
        input_ids=ids,
        attention_mask=attention.long(),
        use_cache=False
    ).logits

    cur = token_logps(
        logits, ids, temperature
    )[:, p-1:]
    assert cur.shape == old.shape == mask.shape
    assert torch.equal(mask.sum(1), lengths)

    delta = (cur-old)[mask]
    ratio = delta.exp()

    assert torch.isfinite(ratio).all()
    assert torch.isfinite(delta).all()

    print(
        "lengths",
        lengths.tolist(),
        "tokens",
        delta.numel(),
    )

    print(
        f"mean_abs_dlogp={delta.abs().mean():.3g} "
        f"max_abs_dlogp={delta.abs().max():.3g} "
        f"ratio=[{ratio.min():.6f}, {ratio.max():.6f}]"
    )

    if ids.device.type == "cpu":
        torch.testing.assert_close(
            ratio,
            torch.ones_like(ratio),
            atol=1e-5,
            rtol=1e-5,
        )

        wrong = token_logps(
            logits,
            ids,
            1.0,
        )[:, p-1:]

        assert (wrong - old)[mask].abs().max() > 1e-3

        print("PASS rollout replay and temperature control")

    return ids[:, p:], lengths


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ift-root",
        type=Path,
    )

    root = parser.parse_args().ift_root

    torch.manual_seed(42)

    # CPU 微型模型验收
    if root is None:
        model = Olmo2ForCausalLM(
            Olmo2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
                max_position_embeddings=64,
                pad_token_id=0,
                eos_token_id=63,
                bos_token_id=1,
            )
        )

        prompt = torch.tensor([
            [1, 4, 7],
        ])

        # 人为让第一条回答提前结束
        def stop(ids, scores):
            return torch.tensor([
                ids.size(1) == 5,
                False,
            ])

        _, lengths = check_replay(
            model,
            prompt,
            stop,
            0.7,
            6,
        )

        assert lengths[0] == 2
        assert lengths[1] > 2

        return

    # 真实 I1 模型验收
    selected = json.loads(
        (root / "outputs/i1-selection.json")
        .read_text(encoding="utf-8")
    )["selected"]

    rows, manifest = load_train_split(1)

    model, tok, digest = load_rollout_model(
        root / selected["adapter"],
        manifest,
        1,
    )

    if digest != selected["adapter_sha256"]:
        raise ValueError("I1 SHA-256 mismatch")

    row = rows[0]

    prompt = tok(
        build_prompt(row["question"], []),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(model.device)

    stop = StopStringCriteria(
        tok,
        [STOP_STRING],
    )

    y, lengths = check_replay(
        model,
        prompt,
        stop,
        0.7,
        256,
    )

    for tokens, n in zip(
        y,
        lengths.tolist(),
        strict=True,
    ):
        gen = describe_generation(
            tok,
            tokens[:n].tolist(),
            prompt.size(1),
            model.config.eos_token_id,
        )

        reward = compute_reward(
            gen["response"],
            row["answer"],
        )["reward"]

        print(
            row["id"],
            n,
            gen["finish_reason"],
            reward,
        )


if __name__ == "__main__":
    main()
