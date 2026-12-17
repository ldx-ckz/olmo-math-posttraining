import torch

from transformers import StoppingCriteriaList

from eval_base import TrackStops


@torch.no_grad()
def sample_group(
    model,
    prompt,
    stop,
    temperature,
    limit,
    g=2,
):
    model.eval()

    x = prompt.repeat(g, 1)

    p = x.size(1)
    eos = model.config.eos_token_id

    tracker = TrackStops(
        stop,
        eos,
        p,
        x,
    )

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
        y.size(1),
    )

    old = torch.stack([
        scores.float()
        .log_softmax(-1)
        .gather(1, y[:, t:t+1])
        .squeeze(1)
        for t, scores in enumerate(out.scores)
    ], dim=1)

    return ids, lengths, old
