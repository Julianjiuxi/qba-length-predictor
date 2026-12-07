# 技术路线与引用溯源

核验日期：2026-11-30。以下使用作者论文、期刊/会议页或官方模型/软件文档；完整条目见 [references.bib](../references.bib)。这里的“相关”不意味着该工作证明了本项目候选配置会更好。

## 直接支撑当前实现

| 工作 | 与本项目的关系 | 应如何引用/避免误用 |
|---|---|---|
| He, Gao, Chen, **DeBERTaV3**, ICLR 2023，[论文](https://arxiv.org/abs/2111.09543)、[微软模型卡](https://huggingface.co/microsoft/deberta-v3-base) | 预训练文本编码器的来源；V3 使用 RTD 与梯度解耦 embedding sharing | 说明 backbone。不能把预训练方法或标准二分类头写成本论文创新 |
| Qiu et al., **Efficient Interactive LLM Serving with Proxy Model-based Sequence Length Prediction**, 2024，[作者全文](https://arxiv.org/html/2404.08509v2) | SSJF 使用 BERT 代理预测输出长度；第 3.1 节讨论回归、分位区间分类、二分类和微调 | 这是与“prompt 编码器 → 长度类 → 调度”最直接的前序路线。仅改用 DeBERTa/Q85 不足以形成调度论文的新贡献 |
| Zheng et al., **LMSYS-Chat-1M**, 2023，[论文](https://arxiv.org/abs/2309.11998)、[数据卡](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) | 多模型真实对话数据来源 | 必须另外说明当前 50k 子集的抽取、tokenizer、目标生成模型；原始数据论文不能证明未知子集的具体来源 |
| Saito & Rehmsmeier, **The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets**, 2015，[期刊全文](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432) | 不平衡二分类下优先观察 PR 性能 | 当前代码报告 sklearn average precision；应明确它不是梯形积分 PR-AUC，也不能只用 AP 代替调度评估 |

SSJF 的原文已讨论二分类分位区间，所以论文应把预测器定位为**现实误差的实例化组件**。有价值的主线是：两个条件误判率、错误与长度的相关性、预测类流入比例怎样与 QBA 的 quota/promotion 和资源理论交互，以及计入预测成本后的净收益。这是本项目的研究定位判断，不是文献已证明的结论。

## 优化设计的依据与后续方向

- **Sun et al., How to Fine-Tune BERT for Text Classification?**，[论文](https://arxiv.org/abs/1905.05583)。提供文本分类微调策略的系统讨论，适合作为输入截断/微调设置的背景。当前 head_tail 使用一半头、一半尾，是本仓库可控实验设置；不宣称复现该文的最优比例或精度。
- **Guo et al., On Calibration of Modern Neural Networks**, ICML 2017，[会议原文](https://proceedings.mlr.press/v70/guo17a.html)。用于区分“概率校准”与“调整分类阈值”。v0.1.x 没有实现温度缩放，仅输出 Brier/NLL/ECE 诊断；后续增加时应安排独立校准数据。
- **Zheng et al., Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions**, 2026，[作者预印本](https://arxiv.org/abs/2604.00499)。讨论随机解码下长度的分布预测和风险感知调度。属于需要比较的较新相关工作；本项目仍是二分类，不能声称实现了其 log-t 分布/TIE 方法。若二分类达到性能瓶颈，可把连续风险分数/分布预测作为后续独立方向。

类别平衡权重、验证约束阈值、动态 padding 和保存哈希属于本轮工程/实验设计。当前没有将“SL≤.15、LS≤.40”归因于某篇论文，也没有声称这两个数是 QBA 最优条件。

## 实现与复现参考

- [Hugging Face Data Collator 官方文档](https://huggingface.co/docs/transformers/v4.46.3/en/main_classes/data_collator)：按 batch padding 的接口语义。本项目使用 tokenizer.pad 自定义 collator，实际固定并测试的 Transformers 版本另见依赖与验收报告。
- [PyTorch 历史版本安装页](https://pytorch.org/get-started/previous-versions/)：云端 CUDA 轮子选择；不代表本地已经测过所有 CUDA 组合。
- [DeBERTa-v3-small 官方模型](https://huggingface.co/microsoft/deberta-v3-small)：模型规模消融，配置固定到查询得到的 revision。

后续论文引用时再次核验预印本是否已有正式出版版本。此清单是围绕当前路线的初轮溯源，不是对所有最新长度预测调度工作的完整系统综述。
