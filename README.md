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

## IFT 实验与课程

按[单卡训练与评估指南](docs/ift-runs.md)选择 I1 checkpoint、运行 I1–I4 配对对照和两套提示评估。方法来源与口径见[实验协议](docs/experiment-protocol.md)。第六课的运行命令与验收标准见 [RFT 采样与筛选](docs/ift-runs.md#rft-rollout)，算法见 [rollout_rft.py](scripts/rollout_rft.py)。
