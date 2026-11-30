# QBA Length Predictor · v0.1.0

独立于 QBA 调度引擎版本管理的 **prompt → short/long** 预测器。目标是建立可信的 Q85 基线，之后通过可复现的消融优化误判结构与推理成本。

**本版本完成软件归一化与候选优化实现，没有声称已经提高真实 Q85 模型精度。** 原交付中可核验的 9,999 条预测属于 Q70；原 50k 训练子集未提供；现在可从固定版本 LMSYS 构建新的可复现 50k 子集。训练后的 Q85 权重和逐请求结果仍需正式训练生成。合成数据测试及预训练骨干 GPU 检查仅验证工程链路。

## 从这里开始

- [LMSYS 50k 数据准备](docs/LMSYS_DATA_PREPARATION.md)：固定资产、授权下载、首轮抽样、计数与防泄漏切分。
- [云端复现步骤](docs/CLOUD_RUNBOOK.md)：安装、固定模型版本、准备数据、训练与导出。
- [归一化记录](docs/VERSION_ALIGNMENT.md)：Q70/Q85、两个阈值、哪些证据缺失。
- [结构与优化路线](docs/ARCHITECTURE.md)：模块职责、消融配置和版本边界。
- [指标协议](docs/EVALUATION_PROTOCOL.md)：两类误判、阈值约束、分组置信区间。
- [引擎接口](docs/SCHEDULER_CONTRACT.md)：保留逐请求真实/预测标签的兼容层与有限请求 smoke。
- [三个训练 seed](docs/SEED_STUDY.md)：固定切分、后台顺序训练、独立阈值与均值/标准差汇总。
- [技术引用与定位](docs/REFERENCES.md)、[BibTeX](references.bib)。
- [本地验收记录](reports/LOCAL_VALIDATION.md)、[原交付审计](reports/legacy_q70_audit.json)。

## 定义

`L_star=1` 是 long，`L_star=0` 是 short。

```text
length_threshold = quantile(training_output_tokens, 0.85)
L_star = (output_len > length_threshold)
long_probability = encoder(prompt) 经 softmax 的 long 分数
L_hat = (long_probability >= decision_threshold)
```

回答长度分位点与概率决策阈值分别保存。371 和 0.2498131 都不是新版本的默认常量。回答 token 计数采用数据源声明的 tokenizer，编码器的 256/512 token 输入预算另行配置。

## 最短路径

在独立 Python 环境安装本项目和所选 PyTorch 后：

```bash
python -m qba_predictor prepare --csv data/raw/full_training.csv --config configs/q85_baseline.json --out data/q85_v1
python -m qba_predictor baseline --prepared data/q85_v1 --config configs/q85_baseline.json --kind length --out runs/length_seed42
python -m qba_predictor train --prepared data/q85_v1 --config configs/q85_baseline.json --out runs/deberta_seed42
python -m qba_predictor export-scheduler --run runs/deberta_seed42 --output runs/deberta_seed42/scheduler.csv
```

正式实验先按云端手册固定 Hugging Face revision，并填写来源、目标后端、长度 tokenizer。准备数据只做一次，后续所有消融复用同一个 `dataset_id`。

## 工程布局

```text
src/qba_predictor/
  data.py          数据验证、重复 prompt/会话分组、训练集分位点
  encoding.py      训练/推理共用编码、head/head_tail、动态 padding
  training.py      单设备微调、梯度累积、混合精度、最佳 checkpoint
  baselines.py     输入长度 LR / 字符 TF-IDF LR
  decisions.py     验证集精确阈值扫描、单/双误判约束
  metrics.py       分类、概率诊断、长度误差结构、分组 bootstrap
  evaluation.py    冻结决策、生成测试报告
  inference.py     离线加载、批量推理、延迟测试
  export.py        带来源核验的调度 CSV
  artifacts.py    哈希、环境、数据与运行版本
  legacy.py        原交付只读审计
  cli.py          命令入口
configs/          基线与逐因素消融
legacy/           合作者原始脚本/说明，按原字节归档，不作为新入口
scripts/          模型版本固定、多种子矩阵、汇总
tests/            防泄漏、约束、保存重载与离线小模型集成测试
```

数据、权重、运行结果默认不进入 Git。每个运行目录保存模型和 tokenizer，可独立复制到云端/本地加载。输出目录非空时拒绝覆盖；失败运行应换一个目录重跑。

软件版本为 `0.1.0`，数据格式为 `schema_version=1`；`dataset_id`、`run_id`、编码器 revision 和 Git commit 分别记录。原调度引擎没有被修改。授权和来源见 [NOTICE.md](NOTICE.md)。
