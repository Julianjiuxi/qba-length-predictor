# 结构与优化路线

状态更新（2026-12-07）：基线已完成三个 Q85 训练 seed，见 [结果记录](RESULTS_Q85.md)；以下候选消融仍是待验证方案。最小运行入口见 [QUICKSTART.md](QUICKSTART.md)。

## 处理流程

```mermaid
flowchart LR
  A[原始问答及 token 长度] --> B[按 prompt/会话连通分组切分]
  B --> C[训练集拟合 Q85 cutoff]
  C --> D[train / validation / test 固定快照]
  D --> E[编码器或轻量基线训练]
  E --> F[验证集选择 checkpoint]
  F --> G[验证集误判曲线与决策阈值]
  G --> H[测试报告与不可混用的运行包]
  H --> I[在线 prompt 推理]
  H --> J[调度 CSV + 来源清单]
```

输入编码只读取 query；回答文本不进入准备后的 split，输出长度和标签仅用于监督和评估。长度 LR 基线例外地只使用输入 token 数。若数据有 conversation ID，可以设置 `data.group_column`；同 prompt 或同会话的连通分量必须整体进入同一 split。近重复语义匹配、跨数据源污染检测不在 v0.1.x 范围内。

## 已实现的优化与验证方式

| 项目 | 实现 | 验证/解释 |
|---|---|---|
| 阈值精度与速度 | 对所有不同分数及端点扫描，O(n log n)，并列分数整体处理 | 不依赖 .1–.9 的粗网格，不保证泛化更好 |
| 任务指标 | 先满足 epsilon_LS 上限，再最小化 epsilon_SL；可加 SL 上限 | 不可行时明确报告，不自动放宽约束 |
| 类别不平衡 | 可选 balanced / sqrt_balanced 交叉熵 | 权重只用训练集类别频率，须与 CE 消融 |
| prompt 截断 | head / head_tail，256 / 512 tokens | 头尾拼接保留两端但省略中间上下文，不是更长上下文的等价替代 |
| 训练开销 | 一次编码、按 batch 动态 padding、AdamW 参数分组、warmup、混合精度、梯度累积、可选 checkpointing | 512 的名义有效 batch 保持 16；不同 dropout/硬件下不承诺逐位等价 |
| checkpoint | 默认按验证集 long AP 选择，避免固定 .5 的 F1 与运行阈值耦合 | AP 为 sklearn average_precision，非梯形 PR-AUC |
| 对照成本 | 输入长度 LR、字符 TF-IDF LR、DeBERTa-v3-small | 同 split、同评价口径，比较精度和推理成本 |
| 推理计时 | warm-up、CUDA synchronize、含 tokenization 的批次延迟 | batch=1 近似串行在线开销；不含批形成等待/预测服务排队 |

所有候选都是**待验证假设**。较长输入、更高 long 权重或较小模型不一定改善实际数据表现；本地集成测试不支持任何精度提升结论。

## 建议消融顺序

1. `q85_baseline.json`：base、head256、普通 CE。先建立统一基线；另外跑 length 与 tfidf 两个便宜对照。
2. `q85_weighted.json`：只改变 sqrt class weight。
3. `q85_head_tail.json`：只改变 256 token 的保留方式。
4. `q85_context512.json`：扩大到 512；batch8 × accumulation2 保持名义有效 batch16。
5. `q85_small.json`：只改编码器规模。
6. `q85_candidate.json`：512 + head_tail + sqrt weight + checkpointing；增加 SL≤.15、LS≤.40 的探索性约束。这些上限不是已经证明的论文需求。只有单因素验证后才解释组合收益。

各配置未写出的字段从 `config.DEFAULT` 继承，并在每次运行中导出完全展开配置。正式矩阵推荐 42/43/44 三个训练 seed，固定数据 split seed42。跨 seed 标准差和 test 的 group bootstrap 区间是两种不同的不确定性，不能混写。

## 运行包

```text
run/
  config.json                 完整有效配置
  dataset_manifest.json       数据来源、训练分位点、split 哈希
  run.json                    软件/Git/依赖/硬件/模型来源/模型文件哈希
  model/                      可离线加载的模型与 tokenizer，或 LR pipeline
  history.json                神经模型训练过程与最佳 epoch
  tokenization_stats.json     输入长度和截断率
  validation_predictions.csv 验证分数与各决策标签
  validation_operating_points.csv
  decision.json               仅从 validation 选择的阈值
  test_predictions.csv        test 逐请求分数与标签
  test_metrics.json           各预先指定策略的独立测试报告
```

v0.1.x 支持单 CPU/GPU。没有实现 DDP、训练中断续跑、温度校准、ONNX 或在线服务排队。输出目录禁止静默覆盖；失败运行保留用于诊断，另建目录重跑。后续新增分布预测/输入特征融合时应单独立实验版本，避免同时改变主要变量。
