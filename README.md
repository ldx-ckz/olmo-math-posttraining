# OLMo Math Post-Training

比较同一个数学模型完成 SFT 后，继续学习人工参考解答、学习模型自产的正确解答、采用可验证奖励做 GRPO，对解题正确率、输出行为和训练成本有何影响。

| 组别 | 起点 | 训练方式 |
|---|---|---|
| A | OLMo-2-0425-1B Base | 直接评估 |
| B | A | 人工参考解答 LoRA SFT |
| C | B | 继续用人工参考解答做 SFT |
| D | B | 采样并筛选正确回答，做 RFT |
| E | B | 在线采样，用最终数值的 0/1 奖励做 GRPO |

C、D、E 从同一个 B checkpoint 独立出发。C 和 D 尽量匹配题目覆盖范围与第二阶段参与 loss 的回答 token 数，并报告实际差异。各组记录 rollout token（含被拒候选）、训练 token、参与 loss 的回答 token 和 GPU 小时。共享 B 的成本与各分支新增成本分别报告。

## 数据

原始数据使用 [GSM8K 官方训练集](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data)。脚本按规范化题面分组，以 SHA-256 排序选出 500 个开发集题面。原始数据版本、文件哈希和开发集 ID 收录在 [划分清单](splits/gsm8k-v1.json)。

| 集合 | 数量 | 用途 |
|---|---:|---|
| 自划 train | 6,973 | 训练、训练用 rollout、提示中的示范 |
| 自划 dev | 500 | 指标调试、超参数与 checkpoint 选择、错误分析 |
| 官方 test | 1,319 | 方案和 checkpoint 冻结后的统一最终评估 |

## Base 基线

所有组使用相同的提示、分词器版本、生成预算和判分规则。开发评估使用固定的两条训练集示范，每题 greedy 生成一次，最多 256 个新 token。遇到 EOS、下一道题标记或生成预算耗尽时停止。预测须有唯一的 `####` 标记，且最后一个非空行须为合法数值答案。

正确率、解析率、截断率均以全部评估题目为分母。对于截断的回答，按实际保留的文本判分。生成长度按生成 token ID 计数，包括触发停止的 token。正式基线按开发集原始顺序分批，批大小为 12。后续各组沿用相同的批大小和题目顺序，以保持推理条件一致。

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
