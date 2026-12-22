# OLMo 2 1B 单卡训练

在 Linux 单卡 32 GB、Python 3.12、可用 BF16 的 CUDA PyTorch 环境中，从项目根目录执行。建议优先对齐历史 I1 的 PyTorch 2.8.0+cu128，并以云端驱动和卡型实测为准。每个阶段使用独立进程串行执行。保留输出目录及日志。官方 test 封存。

## 在已有 AutoDL 实例上更新

原项目由 `olmo-cloud.zip` 解压时，按以下流程增量同步。确认没有运行中的训练、评估或调度进程。FileZilla 站点管理器选择 SFTP。将 AutoDL 的 `ssh -p 端口 用户名@主机` 拆成三个字段，使用平台提供的登录方式，首次连接核对服务器主机密钥。把本地 `outputs/olmo-update-提交号.zip` 上传到 `/root/autodl-tmp/`，等待成功传输。该包只包含本次提交的 `scripts/` 和 `docs/` 文件。

在 AutoDL 终端设置本次的 `ZIP` 文件名和 `SHA256` 后执行。校验失败会中止，备份保存在数据盘。若云端手动修改过这些脚本，先保存差异。保留数据、I1、模型缓存及原有 `outputs/`。

```bash
(
set -eu
cd /root/autodl-tmp
printf '%s  %s\n' "${SHA256:?}" "${ZIP:?}" | sha256sum -c -
test -f olmo-cloud/i1/outputs/i1-selection.json
backup=$(mktemp -d "$PWD/olmo-backup.XXXXXX")
cp -a olmo-cloud/scripts olmo-cloud/docs "$backup/"
echo "Backup: $backup"
unzip -oq "$ZIP" -d olmo-cloud
cd olmo-cloud
python -m compileall -q scripts
)
```

使用已解压的离线缓存，每次新开终端重新设置环境。`OUT` 使用新的版本目录。

```bash
cd /root/autodl-tmp/olmo-cloud
export HF_HOME=/root/autodl-tmp/hf-cache HF_HUB_CACHE=/root/autodl-tmp/hf-cache/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
unset TRANSFORMERS_CACHE
export I1="$PWD/i1" OUT="$PWD/outputs/cloud-v2"
mkdir -p "$OUT/logs"
set -o pipefail
python scripts/check_dora.py
python scripts/check_rl.py
python scripts/check_rl_entry.py
python scripts/check_lora_protocol.py --i1-root "$I1"
```

## 首次部署环境和基线

上传 olmo-cloud.zip 后执行。压缩包含固定 train/dev、I1 选点和评估记录，基座通过 Hugging Face 下载。

```bash
set -euo pipefail
unzip olmo-cloud.zip -d olmo-cloud
cd olmo-cloud
export CUDA_VISIBLE_DEVICES=0
export I1="$PWD/i1"
export OUT="$PWD/outputs/cloud-v1"
mkdir -p "$OUT"
python -m pip install -r requirements.txt bitsandbytes==0.48.2
python -m pip check
nvidia-smi | tee "$OUT/gpu.txt"
python -m pip freeze > "$OUT/environment.txt"
python -c 'import torch, bitsandbytes; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__,torch.cuda.get_device_name())'
python scripts/check_lora_protocol.py --i1-root "$I1"
python scripts/check_rl.py --ift-root "$I1" 2>&1 | tee "$OUT/replay.log"
```

## 回放诊断和吞吐测试

确认离线资产与 CPU 验收通过后使用 GPU。RL 训练和诊断默认 `--precision fp32`，可传 `--precision bf16` 复查历史偏差。FP32 诊断要求每个 micro 至少一个混合组、最大序列比率偏差小于 3e-4、有效裁剪次数为零。若无混合组先扩大题目覆盖面；若首轮已有 GSPO 有效裁剪，暂停正式 RL，核查生成与回放。题号均取自训练集。

```bash
python -u scripts/check_rl.py --ift-root "$I1" --precision fp32 --seeds 42 43 44 --micro 1 2 4 --ids gsm8k-train-00071 gsm8k-train-00000 2>&1 | tee "$OUT/replay-fp32.log"
python -u scripts/benchmark_rl.py --i1-root "$I1" --out "$OUT/bench-r5" --budget 4096 --hourly-rate 3 --target-tokens 131072 --execute
cat "$OUT/bench-r5/summary.json"
```

`benchmark_rl.py` 不传 `--execute` 只预览。B1–B3 固定 G=4，micro 分别为 1、2、4。B4–B5 固定 G=8，micro 分别为 4、8。可用 `--cases B1 B2 B3` 选择子集。每项独立启动 R5 训练，输出目录必须全新；失败项查对应日志。`sampling_tokens_per_second` 覆盖采样、解码和判分，`rollout_tokens_per_second` 还包含反向和参数更新。`--target-tokens` 和 `--hourly-rate` 仅用于单个 R5 训练循环的线性外推和费用记录，示例值不代表冻结预算或当前账单。先比较同 G 下数值验收通过的配置，再在六组统一复测。

## 小预算

run_cloud.py 默认预览。以下函数显式执行，写出逐阶段日志。重新登录后重新设置 I1、OUT 并定义函数。

```bash
run_stage() {
    python -u scripts/run_cloud.py "$@" --i1-root "$I1" --out "$OUT" --execute 2>&1 |
        tee -a "$OUT/$1-$2.log"
}
run_stage lora pilot
run_stage rl pilot --budget 4096
```

LoRA 复用 L1，L2–L6 每组 32 道题、1 轮。RL 从固定 I1 分别开始，每组按完整题组跨过预算后停采。共用 G=4、micro=1、accum=2、温度 0.7，学习率 1e-6，R1 两轮，R2 beta=0.04，其他 beta=0。这些是试跑起点。每个新 adapter 各评估 12 题 2-shot 和 0-shot。试跑只用于核验加载、更新、保存、评估及资源占用。

检查 pilot 下 train_metrics.json、groups.jsonl、steps.jsonl 和评估产物。核对非零更新、首轮概率比和裁剪、KL、熵、截断、混合组比例、显存与吞吐。R4 全部被丢弃时查看分组日志，用新的输出目录增加采样预算。L4 训练评估都用 NF4，L6 检查导出的 adapter 可从原始 Base 加载。以实测 rollout_tokens_per_second 估算各组训练秒数约为预算除以各自吞吐，另计加载、评估与保存。不同试跑使用新的 OUT。

## 正式训练与配对

先跑 seed 42。L1 复用 I1，其他组从 Base 开始，完整三轮、统一取第 2 轮。R1–R6 统一取预算结束时的最终 adapter。正式 RL 预算由试跑后决定，先在 shell 中设置 RL_BUDGET。调整超参时把冻结后的 --lr、--g、--micro、--accum、--r2-beta、--ppo-epochs 传给 rl train。

```bash
run_stage lora train --seeds 42
run_stage lora eval --seeds 42
run_stage lora compare --seeds 42
run_stage rl train --seeds 42 --budget "${RL_BUDGET:?set RL_BUDGET after pilot}"
run_stage rl eval --seeds 42
run_stage rl compare --seeds 42
```

复跑种子建议 43、44。使用同一 OUT，train 和 eval 只传新增种子，compare 传全部种子。新增种子的 L1 从 Base 训练。RL 所有种子共享固定的 seed 42 I1，跨种子波动只覆盖 RL 阶段。可用 --conditions L4 L6 或 --conditions R1 R5 指定待运行条件。已有训练目录会阻止覆盖，中断后保留失败目录到另一个位置，再按条件从头运行。eval 会重写同目录相同配置的评估文件。各阶段可传 --hourly-rate 记录单卡时价。

输出位于 OUT/formal/{lora,rl}/seed-编号/条件。两份 paired-2shot.json、paired-0shot.json 位于各实验线目录。主评估为固定 500 题、batch 12、greedy、最多 256 token。每个种子按题配对并 bootstrap 5000 次，跨种子另报均值和样本标准差。共享训练成本只计一次，整轮试验费用以账单为准。LoRA 第 2 轮报告中的训练时间只累计到第 2 轮，完整三轮耗时取条件根目录的训练报告。L1 引用记录使用绝对路径，迁移机器后按新位置重新生成引用。
