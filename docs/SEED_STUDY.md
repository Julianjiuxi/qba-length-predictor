# 固定数据上的三个训练 seed

## 当前状态与可移植入口

三次训练已经完成，汇总见 [RESULTS_Q85.md](RESULTS_Q85.md)。复现时先按 [QUICKSTART.md](QUICKSTART.md) 准备同一份数据，再运行：

```bash
python scripts/run_matrix.py --prepared data/lmsys_50k_q85_v1/prepared --out runs/repeated --configs configs/q85_reproduction.json --seeds 42 43 44 --device cuda
```

此入口不需要原云端任务目录或 supervisor。以下保留原三 seed 任务的编排说明；`run_seed_study.py` 用于已有任务的监控与严格归档，依赖外部 `plan.json`、`job.json` 和 `single_run_supervisor`，不是新用户的最小复现入口。

## 原任务设置

本轮 seed 为 **42、43、44**。复用已经完成的 seed 42，从同一预训练权重分别训练 43、44；每轮最多 3 个 epoch。prepared 数据只生成一次，数据切分 seed 仍为 42，训练 seed 不参与重新切分。

## 固定条件与输出

- 同一个 `dataset_id`、训练/验证/测试文件和训练集 Q85 cutoff（本轮 371 tokens）。
- 同一个预训练 revision、head 256、batch 32、eval batch 128、BF16、学习率 2e-5、无类别加权。
- 每轮按验证集 long AP 选择 checkpoint，按同一 `long_miss_cap=0.4` 规则确定概率阈值。阈值数值可随 seed 改变；测试集不参与选择。
- 全部三个 seed 均报告；不按测试效果选 seed，也不组合成 ensemble。
- 汇总使用均值和样本标准差（ddof=1）。每个 seed 另做 2,000 次测试会话组 bootstrap；两种不确定性分开解释。

`scripts/run_seed_study.py` 读取固定 `plan.json`，先核验数据、配置与训练源码。单 GPU 依次调用既有单轮 supervisor，每次使用独立 Python 进程；训练后自动导出 scheduler CSV。全部训练完成后重新评估主策略，生成：

```text
per_seed_metrics.csv                 三个 seed 的指标与验证阈值
summary.json                        均值、标准差、范围和协议
plot_data.npz                       对齐的逐请求概率、标签、长度、ID
seed42_primary_evaluation.json      每个 seed 的主策略及 bootstrap
seed43_primary_evaluation.json
seed44_primary_evaluation.json
```

study 日志为 `study.log`、`evaluation.log`，每个 job 有自己的 `training.log`、`status.json`、`result/progress.json`、GPU 监控和模型。`plan.json` 显式列出所有 job；不会扫描目录后混入其他实验。模型、预测表、scheduler CSV 均核验哈希，并检查三轮样本顺序和真实标签一致。

已有或中断的结果不会被覆盖。任何子任务失败都会停止队列并记录错误；应先调查失败原因，再建立新的运行目录，不自动反复重试训练。

## 查看云端进度

```bash
python scripts/run_seed_study.py --study /path/to/existing-study --watch 10
```

Ctrl-C 只停止查看，不中断后台任务。查看器展示每个 seed 的最后状态；已完成 seed 的 GPU 数值是其结束时的快照。查看全卡当前状态可运行 `nvidia-smi`。

## 调度接口的工作边界

本轮只增加独立的 `scheduler_bridge.py`，QBA 仓库与训练源码均保留原样。它核验 CSV 及 sidecar，将长度与真实/预测标签直接映射为 `Request`；到达过程必须显式指定。接口不重算 Q85，不随机替换错误，不裁剪或缩放长度。

`scripts/smoke_scheduler_bridge.py` 只允许 1–128 个请求，默认取导出顺序前 32 条，在同一 Poisson 到达序列下顺序执行 FCFS、QBA。这是接口 smoke，不是正式调度收益实验。输出包含样本、到达过程、引擎源码哈希、配置、完成数量和原始指标，不据此选择负载或宣称收益。

```bash
python scripts/smoke_scheduler_bridge.py \
  --csv /path/to/result/scheduler.csv \
  --qba-root /path/to/qba-llm-serving \
  --config /path/to/qba-llm-serving/configs/ipccc_base.yaml \
  --requests 32 --arrival-rate 8 --arrival-seed 20261130 \
  --out /path/to/new/compatibility_smoke
```

旧引擎没有外部 heap 参数，因此兼容层仅在调用期间临时替换 simulator 的工作负载入口，结束或异常后恢复入口、时间常量和 RNG。只支持主线程串行调用，进程间并行；不要同进程中并发调用引擎。本轮不支持 steady-state trimming，不计入预测服务开销。

后续若需要一个小规模调度案例，沿用 `prepare_replay` / `make_request_heap` 接口，事先固定少量负载与到达 seed 即可。当前接口 smoke 与后续的调度收益结论须分开报告。
