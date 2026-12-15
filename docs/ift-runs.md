# 第一至五课的单卡运行指南

原论文方法、工程适配与项目研究改动见[实验协议](experiment-protocol.md)。以下命令从仓库根目录运行。先按 README 准备训练集、环境和模型。每次训练使用新目录，预实验与正式结果分开。

## 本地检查 · Windows PowerShell

```powershell
$python = (Resolve-Path '..\.venvs\pytorch-cuda\Scripts\python.exe').Path
$env:HF_HUB_CACHE = Join-Path (Get-Location).Path 'data/hf-cache'
$env:HF_HUB_OFFLINE = '1'
$revision = 'a1847dff35000b4271fa70afc5db10fd29fedbdf'
& $python -B scripts/check_evaluator.py
& $python -B scripts/check_ift.py
& $python -B scripts/train_ift.py --help
```

CPU 正确性通过后可在本地 GPU 进行以下小规模验收。5 题、微批 2、累积 2，每轮 2 次更新，检查第 1 轮和最终报告分别有 2、4 次更新。

```powershell
$run = 'outputs/i1_schedule_smoke'
& $python scripts/train_ift.py --output-dir $run --limit 5 --epochs 2 --micro-batch-size 2 --grad-accum 2 --scheduler cosine --warmup-ratio 0.03
if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
foreach ($shots in 0, 2) {
    & $python scripts/eval_base.py --revision $revision --adapter "$run/epoch-1/adapter" --num-shots $shots --limit 3 --batch-size 12
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
}
```

`dev_smoke_3_batch_12_0shot` 应显示空示范列表，`dev_smoke_3_batch_12` 应显示固定两个 ID。检查首条提示、标注率、截断可解析数和 adapter 哈希。完整评估用 `--batch-size 12`，主目录为 `dev`、辅助目录为 `dev_0shot`，长度诊断可加 `--max-new-tokens 512` 生成独立后缀。Base 的对应目录带 `base_` 前缀。旧的 2-shot 报告可以单独汇总。

## I1 预实验 · 云端 Bash

这是供手动执行的预实验方案。单卡 32GB 先用少量训练题试出微批和激活重算组合，固定每次有效更新 16 道题（最后一批除外）。下例微批 4、累积 4，默认启用梯度检查点，关闭时添加 `--no-gradient-checkpointing`。固定单价时，可给训练与评估命令分别添加 `--hourly-rate`，单位为人民币元/小时。

```bash
set -euo pipefail
rev=a1847dff35000b4271fa70afc5db10fd29fedbdf
export HF_HUB_CACHE="$PWD/data/hf-cache"
runs=()
for recipe in constant-2e-4 cosine-1e-4 cosine-2e-4; do
    dir="outputs/pilot-$recipe"
    runs+=("$dir")
    schedule=${recipe%%-*}
    lr=${recipe#*-}
    warmup=0
    if [[ "$schedule" == cosine ]]; then warmup=0.03; fi
    python scripts/train_ift.py --variant I1 --output-dir "$dir" --seed 42 \
        --micro-batch-size 4 --grad-accum 4 --epochs 3 \
        --scheduler "$schedule" --learning-rate "$lr" --warmup-ratio "$warmup"
    for ckpt in "$dir/epoch-1" "$dir/epoch-2" "$dir"; do
        python scripts/eval_base.py --revision "$rev" --adapter "$ckpt/adapter" --batch-size 12
    done
done
python scripts/select_i1.py "${runs[@]}" --report outputs/i1-selection.json
```

每轮写入 adapter 与累计训练报告。前两轮用 `epoch-1/` 和 `epoch-2/`，最后一轮直接用训练目录。选择脚本按完整 dev 的 2-shot 正确率排序，平局优先较早轮次，再按路径排序。只用 dev 选方案，保留全部候选得分。初始 3% 预热步数向上取整，最多为总更新数减一，首步为峰值除以预热步数；余弦进度按已完成的优化器更新数计算。

## 冻结 I1 并跑对照 · 云端 Bash

如果选中了三轮计划中的第 1 轮，I2–I4 同样采用三轮调度并读第 1 轮，直接改为一轮会改变学习率曲线。下例复用选中的 I1 并提取实际训练参数。用新种子复跑时，四组都按冻结的计划重训并取同一轮。保存的 adapter 可作为新阶段的初始化；继续同一优化轨迹还需要优化器和调度器状态。

```bash
set -euo pipefail
rev=a1847dff35000b4271fa70afc5db10fd29fedbdf
export HF_HUB_CACHE="$PWD/data/hf-cache"
read -r i1 epoch total seed micro accum lr schedule warmup gc < <(python - <<'PY'
import json
from pathlib import Path
chosen = json.loads(Path("outputs/i1-selection.json").read_text())["selected"]
c = chosen["training_config"]
print(Path(chosen["adapter"]).parent, chosen["epoch"], c["planned_epochs"], c["seed"],
      c["micro_batch_size"], c["grad_accum"], c["learning_rate"], c["scheduler"],
      c["warmup_ratio"], "--gradient-checkpointing" if c["gradient_checkpointing"] else "--no-gradient-checkpointing")
PY
)
compare=(--i1 "$i1")
python scripts/eval_base.py --revision "$rev" --adapter "$i1/adapter" --batch-size 12 --num-shots 0
for variant in I2 I3 I4; do
    dir="outputs/${variant}_seed$seed"
    python scripts/train_ift.py --variant "$variant" --output-dir "$dir" --seed "$seed" \
        --epochs "$total" --micro-batch-size "$micro" --grad-accum "$accum" "$gc" \
        --scheduler "$schedule" --learning-rate "$lr" --warmup-ratio "$warmup"
    if (( epoch < total )); then dir="$dir/epoch-$epoch"; fi
    for shots in 0 2; do
        python scripts/eval_base.py --revision "$rev" --adapter "$dir/adapter" --batch-size 12 --num-shots "$shots"
    done
    compare+=("--${variant,,}" "$dir")
done
for name in dev dev_0shot; do
    python scripts/compare_ift.py "${compare[@]}" --eval-dir "$name" --report "outputs/compare-$name.json"
done
```

多种子时每个参数可接多个目录，如 `--i1 path42 path43 path44`，对应提供 I2–I4 的目录，按报告里的种子配对。报告包含各组训练与评估明细、每个种子的配对区间和跨种子均值、样本标准差。`--billed-cost-cny` 记录整批账单金额，同一账单只归集一次。核算实验总开支时，预实验及额外训练轮次按每条完整轨迹的最终报告计一次，另加各次评估，避免累加中间轮的累计时间。

<a id="rft-rollout"></a>

## 第六课 · RFT 采样与筛选

[筛选实现](../scripts/rollout_rft.py)沿用 RFT 的最终答案核验、有序方程序列去重和编辑距离择优。单卡分批生成，用受限算术解析器核验标注。项目将最终答案的 0/1 奖励与入选条件分开记录，达到长度上限的回答仍参与奖励统计，筛选时排除。正式实验使用完整 I1 的训练集输出构建 I6 训练数据，具体对照见[实验协议](experiment-protocol.md)。

### Windows PowerShell · CPU 与本地 GPU 验收

沿用前文环境。先运行 CPU 用例，确认方程序列去重、同键代表替换、失败分类和分批编号。通过后，用已有 I1 短训 adapter 验证实际生成。重跑时更换输出目录。

```powershell
& $python -B scripts/check_rollout.py
if ($LASTEXITCODE -ne 0) { throw 'Rollout checks failed' }
& $python -B scripts/rollout_rft.py --adapter outputs/ift_i1_smoke/adapter --output-dir outputs/rft_rollout_check --limit 4 --group-size 4 --sample-batch-size 2 --temperature 0.7 --seed 42
```

在 `candidates.jsonl` 中检查 4 道题各有 4 条候选，每题的编号为 0 到 3。候选生成 token 之和应等于 `metrics.json` 的 `rollout_tokens`。核对 `selected.jsonl` 的记录都能按题目 ID 和采样编号追到通过筛选的候选。短训模型允许没有候选入选，正例筛选由 CPU 用例覆盖。

### 云端 Bash · 正式 I1 的采样预实验

```bash
adapter=$(python -c 'import json; print(json.load(open("outputs/i1-selection.json"))["selected"]["adapter"])')
python scripts/rollout_rft.py --adapter "$adapter" --output-dir outputs/rft_pilot --limit 64 --group-size 32 --sample-batch-size 4 --temperature 0.7 --seed 42
```

用 `metrics.json` 的 `prefixes` 比较 4、8、16、32 条候选的题目覆盖、去重后的推理路径数和生成 token 预算。若选择较小的 G，须在每题的前 G 条候选上重新筛选。

<a id="matched-stage2"></a>

## 第七课 · I5/I6 对照

在本地运行 `scripts/check_stage2.py`，沿用前面的 PowerShell 与缓存设置。检查同题配对、异常候选拒绝、固定种子重现和有效标签计数。若短测未选出任何回答，数据准备脚本会主动报错。

完整训练集 rollout 完成后，在云端 Bash 从仓库根目录执行。以下学习率和训练配置用于预实验。

```bash
set -euo pipefail
rev=a1847dff35000b4271fa70afc5db10fd29fedbdf
adapter=$(python -c 'import json; print(json.load(open("outputs/i1-selection.json"))["selected"]["adapter"])')
python scripts/prepare_stage2.py --rollout-dir outputs/rft_full --output-dir outputs/stage2 --seed 42
cat outputs/stage2/metrics.json
for variant in I5 I6; do
    run="outputs/${variant}_seed42"
    python scripts/train_ift.py --variant "$variant" --init-adapter "$adapter" \
        --stage2-dir outputs/stage2 --output-dir "$run" --epochs 1 --seed 42 \
        --micro-batch-size 4 --grad-accum 4 --learning-rate 1e-4 \
        --scheduler cosine --warmup-ratio 0.03
    python scripts/eval_base.py --revision "$rev" --adapter "$run/adapter" --batch-size 12
done
```

在训练报告中核对两组的 `init_adapter_sha256` 与 `stage2_pair_sha256` 一致，实际监督 token 与数据报告相符。预算差距以 1% 以内为预实验目标，同时记录实际差距和两组更新数。将 I5、I6 与同一 I1 的固定 dev 评估配对比较。
