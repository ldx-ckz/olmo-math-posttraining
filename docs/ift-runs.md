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
