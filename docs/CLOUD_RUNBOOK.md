# 云端复现手册

## 0. 本次交付与必要输入

当前提供独立仓库代码、历史审计、配置、测试和已完成的三 seed Q85 汇总记录。最小复现入口见 [QUICKSTART.md](QUICKSTART.md)，实际结果与配置见 [RESULTS_Q85.md](RESULTS_Q85.md)。重新训练需要按数据准备文档获取完整语料；原 ZIP 只有旧测试预测，不应把旧 9,999 条预测当作完整训练集。

最小 CSV 字段：`query,input_len,output_len`。长度必须是正整数 token 数，query 是运行时实际可见的 prompt。如果原应用有 system prompt 或多轮上下文，应在上游把实际上下文确定性地序列化到 query，并记录方法；不能把回答放进 query。

准备数据前，在配置 `data` 中填写：

```json
{
  "quantile": 0.85,
  "source": "数据集与抽取版本/生成脚本 commit",
  "target_model": "回答生成模型及 revision；混合来源则明确写 mixed",
  "length_tokenizer": "用于 input_len/output_len 的 tokenizer 及 revision",
  "group_column": "conversation_id"
}
```

没有会话 ID 时用 null，仍按相同 prompt 分组。默认的 `unspecified` 表示来源待补，不是推测出的后端。解码设置、输出截断上限、语言/模型筛选和内容过滤另存一份数据说明；这些会影响回答长度的可预测性。

## 1. 环境与代码

推荐独立 Linux Python 3.10/3.11 环境。以下 CUDA 12.4 命令来自 [PyTorch 官方历史版本页](https://pytorch.org/get-started/previous-versions/)，需与云端 GPU/驱动匹配。新 GPU 架构若需要更新 PyTorch，固定对应版本并重新运行 smoke tests，勿把不同环境默认为同一基线。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-cloud.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python -m pytest -q
python -m qba_predictor --version
mkdir -p runs
python -m pip freeze > runs/cloud-environment.lock.txt
```

CPU smoke 环境可将 torch 的 index 改为 `https://download.pytorch.org/whl/cpu`。本地已测环境记录在 `reports/LOCAL_VALIDATION.md`；PyTorch 2.6.0+cu124 / RTX 4080 SUPER 已用于完成三 seed 训练，其他 CUDA/硬件组合应另行验证。直接依赖已固定，最终完整环境以 pip freeze 和每次 run.json 的 installed_distributions 为准。

若拿到的是随交付提供的 `.bundle`，可先 `git clone qba-length-predictor-v0.1.0.bundle qba-length-predictor`，再进入该目录运行上述命令；bundle 包含独立 Git 历史与 tag。源代码 ZIP 适合直接上传，但不包含 `.git`。

## 2. 一次性固定模型 revision

```bash
python scripts/pin_models.py --configs configs/q85_baseline.json configs/q85_weighted.json configs/q85_head_tail.json configs/q85_context512.json configs/q85_small.json configs/q85_candidate.json --out configs/cloud_pinned
```

生成的是完全展开且 revision 已固定的配置。保存/提交这些配置及 `model_sources.json`。云端网络受限时，也可以提前下载完整 HF checkpoint，把 `model.name` 改成本地目录；模型加载禁止 remote code。没有强制设置镜像地址，需要镜像时由运行环境显式设置并记录。

上一步填写的数据来源信息至少应进入用于 prepare 的配置。其他训练配置中的来源占位符不会覆盖 `dataset_manifest.json`；以该 manifest 的实际来源为准。

## 3. 准备一次数据，先跑轻量对照

从官方 LMSYS 重新构建 50k 子集时，先执行 [固定资产与数据准备流程](LMSYS_DATA_PREPARATION.md)。该流程已经调用 prepare，并输出 `data/lmsys_50k_q85_v1/prepared`，后续直接复用这个目录和 `configs/cloud_local` 配置，无须再次 prepare。这个新子集不声称复现合作者未知的原 50k 抽样成员。

```bash
python -m qba_predictor prepare --csv data/raw/full_training.csv --config configs/cloud_pinned/q85_baseline.json --out data/q85_v1
python -m qba_predictor baseline --prepared data/q85_v1 --config configs/cloud_pinned/q85_baseline.json --kind length --out runs/length_seed42
python -m qba_predictor baseline --prepared data/q85_v1 --config configs/cloud_pinned/q85_baseline.json --kind tfidf --out runs/tfidf_seed42
```

查看 `data/q85_v1/manifest.json`：分位点来自 train；每个 split 都应有两类；重复 prompt/会话组不跨集合。不能因 test 成绩不好而反复换 split seed。应检查实际行数比例和分组大小，特别是某个重复 prompt 占比异常大的情况。

## 4. 训练 Q85 基线

下面是通用基线命令。复现已记录的三 seed 示例时，使用 `configs/q85_reproduction.json`：它固定 batch32、eval batch128 和 BF16；通用配置的 batch16 / eval batch32 与历史运行不同。

```bash
python -m qba_predictor train --prepared data/q85_v1 --config configs/cloud_pinned/q85_baseline.json --out runs/deberta_baseline_seed42 --device cuda
```

这一步完整输出训练历史、最佳模型、验证分数、所有预定义决策阈值和测试报告。分数没有做温度校准；prior_match 只是类别比例匹配。

缺省自动选择 bf16（GPU 支持时），否则 fp16；CPU 使用 fp32。若显存不足，减少 batch_size 并相应增加 gradient_accumulation，创建新配置名并记录更改。v1 不支持训练中断续跑；失败运行保留日志，用新目录重新开始。

## 5. 控制变量后再跑组合

```bash
python scripts/run_matrix.py --prepared data/q85_v1 --out runs/ablation --configs configs/cloud_pinned/q85_baseline.json configs/cloud_pinned/q85_weighted.json configs/cloud_pinned/q85_head_tail.json configs/cloud_pinned/q85_context512.json configs/cloud_pinned/q85_small.json --seeds 42 43 44 --device cuda
python scripts/summarize_runs.py --root runs/ablation --output runs/ablation_summary.csv
```

矩阵顺序执行；不要在小显存 GPU 上并发启动多个编码器。随后才考虑 `q85_candidate.json`。基线单次运行和矩阵 seed42 不能当两个独立 seed 汇总。

`run.json.status=constraints_infeasible` 表示主策略在验证集上没有满足双约束；不自动降低标准或把它写成优化成功。可查看 validation_operating_points.csv 研究误差边界，但不要根据 test 重新挑阈值。

## 6. 独立复算、推理、成本与调度导出

```bash
python -m qba_predictor evaluate --run runs/deberta_baseline_seed42 --output runs/deberta_baseline_seed42/test_recheck.json --bootstrap 2000
python -m qba_predictor predict --run runs/deberta_baseline_seed42 --csv data/q85_v1/test.csv --output runs/deberta_baseline_seed42/reloaded_predictions.csv --batch-size 32 --device cuda
python -m qba_predictor benchmark --run runs/deberta_baseline_seed42 --csv data/q85_v1/test.csv --output runs/deberta_baseline_seed42/latency.json --batch-sizes 1 8 32 --warmup 5 --iterations 100 --device cuda
python -m qba_predictor export-scheduler --run runs/deberta_baseline_seed42 --output runs/deberta_baseline_seed42/scheduler.csv
```

0.1.1 起，CPU 推理自动使用 FP32，可加载原来以 BF16/FP16 训练的运行包，不修改原始配置、模型或决策阈值。新推理/计时记录包含实际 device 和 precision；跨精度分数不保证逐位相同。

推理最低要求 query 列；length 基线还需要 input_len。线上 query 不需要真实回答。`--policy default` 等可以应用该 run 已在验证集上保存的其他 operating point，不能另给一个从 test 上挑出的阈值。

benchmark 包含 tokenizer、数据转移、forward 和 softmax，排除模型加载、预测服务排队、batch 形成等待。batch 延迟不能除以 batch_size 后当成请求 p99。对 QBA 做净收益时还要测量/建模这些额外成本。

调度接入步骤见 [SCHEDULER_CONTRACT.md](SCHEDULER_CONTRACT.md)。export 本身没有运行原调度引擎，也没有自动把预测开销加进到达时间。

## 7. 保存与报告

保留源数据哈希、prepared 目录、整个 run 目录、展开配置、Git tag/commit、GPU/驱动信息及 freeze 文件。跨硬件/库版本承诺统计复现，不承诺逐位相同。

论文结果至少同时列出：两类误判、long AP/F1、预测类比例、长度误差结构、多训练 seed 波动、测试组 bootstrap 区间、batch1 延迟和端到端调度净收益。accuracy 只作为其中一个指标。后续若据 test 反复迭代，另留未见的最终评估数据。
