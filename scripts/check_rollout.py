from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from rollout_rft import (
    check_equation, classify_group, compute_reward, count_group,
    edit_distance, equation_key, sample_question, screen,
    select_rft_candidates, summarize_rollouts,
)


def candidate(q, i, text, reason="eos"):
    return {
        "id": q, "sample_id": i, "question": "3 + 2?", "response": text,
        "finish_reason": reason, "output_tokens": 10,
        **compute_reward(text, "#### 5"),
    }


def main():
    assert compute_reward("#### 5.0", "#### 5")["reward"] == 1
    for response in ("#### 4", "5", "#### 5\n#### 5", "#### 5/6"):
        assert compute_reward(response, "#### 5")["reward"] == 0
    assert check_equation("-(3 + 2) / 2 = -2.5")
    assert check_equation("1 / 3 = .333")
    assert check_equation("7//2=3") and not check_equation("7/2=3")
    assert check_equation("-7//2=-4") and not check_equation("7//0=3")
    for invalid in ("1/0=5", "abs(-5)=5", "3+2=6", "2**3=8", "3+2", "1=1=1"):
        assert not check_equation(invalid)
    assert equation_key("<<3 + 2 = 5>>") == ("3+2=5",)
    assert equation_key(
        "<<3+2=5>><<1+1=2>>") != equation_key("<<1+1=2>><<3+2=5>>")
    assert equation_key("<<3+2=5>") is None
    assert equation_key("#### 5") == ()
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("abc", "") == 3

    rows = [
        candidate("q", 0, "<<3+2=5>>\n#### 5"),
        candidate("q", 1, "<<2+3=5>>\n#### 5"),
        candidate("q", 2, "A different explanation. <<3 + 2 = 5>>\n#### 5"),
        candidate("q", 3, "<<3+2=6>>\n#### 5"),
        candidate("q", 4, "#### 5", "length"),
        candidate("q", 5, "#### 6"),
    ]
    assert rows[3]["reward"] == 1 and screen(rows[3]) == "equation_failed"
    assert screen(rows[4]) == "truncated_correct"
    assert screen(rows[5]) == "answer_failed"
    selected = select_rft_candidates(rows)
    assert [s["sample_id"] for s in selected] == [2, 1]
    assert selected[0]["answer"] == rows[2]["response"]
    assert select_rft_candidates([rows[0], rows[2]])[0]["sample_id"] == 0
    assert classify_group([1, 0]) == "mixed"
    for invalid in ([], [0, 2], [-1]):
        try:
            classify_group(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)

    totals = Counter()
    for q, rewards in enumerate(([0]*4, [1]*4, [1, 0, 1, 0])):
        group = [candidate(str(q), i, "#### 5" if r else "#### 6")
                 for i, r in enumerate(rewards)]
        totals.update(count_group(group, select_rft_candidates(group)))
    m = summarize_rollouts(totals)
    assert m["num_questions"] == 3 and m["num_candidates"] == 12
    assert m["candidate_accuracy"] == 0.5 and m["rollout_tokens"] == 120
    assert m["coverage_rate"] == 2 / 3 and m["selection_rate"] == 2 / 12
    assert m["all_wrong_rate"] == m["all_correct_rate"] == m["mixed_rate"] == 1 / 3

    def fake_generate(model, tokenizer, prompts, stop, *, temperature):
        assert len(set(prompts)) == 1 and temperature == 0.7
        return [{"response": "#### 5", "finish_reason": "eos"} for _ in prompts]

    args = SimpleNamespace(group_size=5, sample_batch_size=2, temperature=0.7)
    record = {"id": "q", "question": "3 + 2?", "answer": "#### 5"}
    with patch("rollout_rft.generate_batch", side_effect=fake_generate) as generate:
        group = sample_question(None, None, record, None, args)
        assert generate.call_count == 3
        assert [c["sample_id"] for c in group] == list(range(5))
    print("All rollout checks passed.")


if __name__ == "__main__":
    main()
