# OLMo Math Post-Training

在 OLMo-2-0425-1B 和 GSM8K 上，研究指令微调、参数高效适配和可验证奖励强化学习对数学正确率、输出行为与训练成本的影响。

## 实验规划

| 方向 | 条件数 | 核心问题 |
|---|---|---|
| IFT / SFT | 6 | 监督内容、loss 范围和解答来源各有何影响？ |
| LoRA | 6 | 低秩容量、等参数量注入、量化、参数化与初始化如何影响效果和成本？ |
| PPO / GRPO | 6 | 六种策略优化方法怎样影响正确率、训练稳定性与采样效率？ |

标准 LoRA r8 SFT 是 IFT 和 LoRA 的共享基线，也是六个 RL 条件的统一起点。计入已有的组外 Base，合计 **18 个独立条件，其中 17 个需要训练**。完整矩阵、控制变量、预算和统计口径见[实验协议](docs/experiment-protocol.md)。

## 数据

原始数据使用 [GSM8K 官方训练集](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data)。脚本按规范化题面分组，以 SHA-256 排序选出 500 个开发集题面。原始数据版本、文件哈希和开发集 ID 收录在 [划分清单](splits/gsm8k-v1.json)。

| 集合 | 数量 | 用途 |
|---|---:|---|
| 自划 train | 6,973 | 训练、训练用 rollout、提示中的示范 |
| 自划 dev | 500 | 指标调试、超参数与 checkpoint 选择、错误分析 |
| 官方 test | 1,319 | 方案和 checkpoint 冻结后的统一最终评估 |

## Base 基线

已有 Base 在固定 2-shot 协议下评估了 500 道开发题，正确率 **34.00%**，解析率 **97.20%**，截断率 **2.20%**，平均生成 **101.26 token**。后续主评估沿用这套提示、分词和生成设置。原始指标与运行配置见 [Base 开发集报告](results/base_dev.json)。

### 复现命令

在项目根目录运行。需要 Python 3.12、支持 BF16 的 CUDA GPU 和 CUDA 版 PyTorch。

```powershell
$python = (Resolve-Path '..\.venvs\pytorch-cuda\Scripts\python.exe').Path
$dataRevision = '3101c7d5072418e28b9008a6636bde82a006892c'
New-Item -ItemType Directory -Force -Path data/raw
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/openai/grade-school-math/$dataRevision/grade_school_math/data/train.jsonl" -OutFile data/raw/train.jsonl
& $python scripts/prepare_gsm8k.py
& $python scripts/check_evaluator.py

& $python -m pip install -r requirements.txt
$env:HF_HUB_CACHE = Join-Path (Get-Location).Path 'data/hf-cache'
$modelRevision = 'a1847dff35000b4271fa70afc5db10fd29fedbdf'
& $python scripts/eval_base.py --revision $modelRevision --limit 3
& $python scripts/eval_base.py --revision $modelRevision --batch-size 12
```

完整评估的环境信息、指标和耗时写入 `results/base_dev.json`。逐题预测写入 `outputs/base_dev/predictions.jsonl`，由 Git 忽略。相同命令再次运行会重写对应的输出。评估耗时覆盖生成、判分和逐题写盘，从模型加载完毕开始计时。

## IFT 实验

在 GSM8K dev 上，完整人工解答微调（I1）的 2-shot 正确率为 **44.4%**，继续学习筛选后的自产解答（I6）达到 **45.8%**。六组结果、选点过程和逐题分析见 [IFT 实验报告](docs/ift-report.md)。

分组、选点规则和评估口径见[实验协议](docs/experiment-protocol.md)。代码入口包括 [IFT 训练](scripts/train_ift.py)、[I1 选点](scripts/select_i1.py)、[RFT 采样与筛选](scripts/rollout_rft.py)和 [I5/I6 配对数据准备](scripts/prepare_stage2.py)。

## LoRA 实验

六组沿用 I1 的训练数据和第 2 轮检查点口径。GSM8K dev 500 题上，DoRA（L5）在 2-shot 下答对 **223 题（44.6%）**，标准 LoRA（L1）答对 **222 题（44.4%）**。0-shot 下，等参数量的 QV r46（L3）与 DoRA 均答对 **232 题（46.4%）**。结果来自训练种子 42。

[LoRA 实验报告](docs/lora-report.md)给出六组逐题得失、配对区间、训练成本和独立的 PiSSA 精度试验。另见[汇总数据](results/lora-seed42/summary.json)、[训练入口](scripts/train_lora.py)、[评估入口](scripts/eval_base.py)和[配对统计](scripts/compare_lora.py)。

## RLVR 实验

R1–R6 从同一个 I1 检查点出发，每组的生成预算为 262,144 个 token，训练种子为 42。在 GSM8K dev 500 题上，Dr.GRPO（R3）在 2-shot 下答对 **227 题（45.4%）**，比 I1 多 5 题。0-shot 下，DAPO-style（R4）答对 **230 题（46.0%）**，比同一提示下的 I1 多 4 题。两种提示下，六组相对 I1 的配对 95% 区间均跨零。

[RLVR 实验报告](docs/rlvr-report.md)分析六组的逐题得失、提示变化、采样效率和训练成本。另见[汇总数据](results/rlvr-seed42/summary.json)、[训练入口](scripts/train_grpo.py)、[评估入口](scripts/eval_base.py)和[配对统计](scripts/compare_rl.py)。
