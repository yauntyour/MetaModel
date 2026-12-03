# 实验配置（configs/）

`configs/` 保留正式训练、稳定性代理实验与 SFT 的作业配置。配置中的路径是云端主机（`/app/v9/...`、`/home/kxqandccx/...`）的绝对路径，复现时需改成自己的数据与输出路径。

## 主运行与 SFT

| 文件 | 说明 |
| --- | --- |
| `v9_10b_onecycle.json` | V9 10B 主运行：D240/L13/E8/K2，OneCycle，3×L20，98,304 tok/step |
| `continue79_z2e6_2gpu.json` | 从 79k best 续训补齐 10B，z_loss=2e-6，2×L20 |
| `sft_mix_v2_continue79_job.json` | SFT init=续训 best |
| `sft_mix_v2_final_job.json` | SFT init=10B final（对照） |

## 稳定性与救援实验

| 前缀 | 内容 |
| --- | --- |
| `proxy_98k_*` | 98k 漂移救援代理：z-loss 扫描（1e-5…5e-8）、冻结、缩放、branch 宽度、50M 预算 |
| `proxy_ffn_*` | 最后一层共享 FFN / branch norm 对照（200M 预算） |
| `screen79_*` | 79k 附近的小预算筛选（16M 预算） |
| `stage2_*` | stage-2 100M token 续训（对照组与 z_loss=2e-6 救援组） |

## 脚本

| 文件 | 说明 |
| --- | --- |
| `tcd_launch_v9_base.py` | 生成 V9 基础训练作业模板 |
| `tcd_queue_job.py` | TensorConsole 作业排队 |
| `tcd_python_rank.sh` | 多卡 rank 启动包装 |
| `run_sft_queue.sh` | SFT 作业排队（等待 GPU 空闲后提交两个 SFT） |
| `chat_probe.py` | 逐 token 打印 top-3 概率的对话诊断 |
| `compare_continue79.py` | 续训 best/final 权重与指标对比 |
| `complete.py` | 用 `model(x).logits` 做纯文本补齐（不依赖 run.py） |
| `eval_v9_sources.py` | 按数据源分别评估 |
| `profile_v9_step.py` | 单步性能剖析 |

`train_sft.py`（SFT 训练入口）已放在仓库根目录，作业配置中的 `script` 字段对应它。

> 所有 `*_job.json` 中的 `TC_TOKEN` 已脱敏为 `<redacted>`。
