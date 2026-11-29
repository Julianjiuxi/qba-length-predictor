# 指标与选择协议 v1

## 必须分开保存的量

- `q=.85`：训练输出长度分位点参数；实际 long 占比受并列值影响，不保证恰好 15%。
- `length_threshold`：训练集计算出的回答 token cutoff。只在 prepare 拟合一次。
- `decision_threshold`：编码器 long 分数的决策阈值，只在 validation 选择。
- 编码器 `max_length`：输入预算，与回答 cutoff、目标 LLM tokenizer 均不同。

标签与预测边界分别使用 `output_len > cutoff`、`score >= threshold`。全部短、全部长的端点都参与阈值扫描；全部短的阈值可能略高于 1，属于显式决策端点。

## 核心指标

混淆矩阵行是真实 short/long，列是预测 short/long：`[[TN, FP], [FN, TP]]`。

- `epsilon_sl = FP/(TN+FP)`：短误判成长。
- `epsilon_ls = FN/(TP+FN)`：长误判成短。
- long precision / recall / F1、balanced accuracy、accuracy、always-short accuracy。
- `average_precision_long`、ROC-AUC。长类稀少时重点报告 AP 和两类条件误判率。
- 真实与预测 long 比例，避免忽略阈值导致的队列流入变化。
- `long_token_miss_fraction`：漏判 long 的回答 token 总量 / 所有真实 long 的回答 token 总量。
- `pred_short_long_token_fraction`：预测 short 队列中来自真实 long 的回答 token 占比。
- 混淆矩阵各格中的长度均值和 p95，用来检查错误与长度的相关性。
- `chi_pred_count_ratio = predicted_short_count/(k * predicted_long_count)`：仅是理论中的计数供需指标，不等于容量、吞吐或稳定性判据。没有预测 long 时输出 null。
- Brier、NLL、10 个等宽分箱的 long 概率 ECE 是未经校准分数的诊断；它们不构成“概率已校准”的证明。

分母为零的指标记录 null。不可把没有 long 的子集误写成 long 漏判率为零。

## 阈值策略

| policy | 验证集选择准则 |
|---|---|
| default | 固定 .5 |
| prior_match | 预测 long 比例最接近训练集 long 比例；不是概率校准 |
| accuracy | 最大准确率 |
| f1_long | 最大 long F1 |
| balanced_accuracy | 最大两类平均正确率 |
| long_miss_cap | 满足 LS cap 与可选 SL cap，再最小化 SL；并列时优先更低 LS |
| conditional_cost | 在显式约束内最小化 `cost_sl*epsilon_sl + cost_ls*epsilon_ls` |

`conditional_cost` 是按类条件率加权的风险，不是默认按样本比例加权的总体损失，更不是已经推导出的排队延迟代价。两个 cost 必须作为研究参数报告。

缺省 LS cap=.40 是继承交付意图的**探索约束**。候选的 SL cap=.15 也不是最终验收标准。验证集可行不保证测试集可行；报告另外给出 test 是否满足约束。不可行运行仍保留模型和所有结果，`run.json.status=constraints_infeasible`，默认推理/导出拒绝使用该主策略。

## 数据、选择与置信区间

按 prompt/会话组拆成约 70/10/20；比例是组比例。train 用于拟合权重和回答 cutoff，validation 用于 checkpoint/策略选择，test 只用于最终评价。v1 的 checkpoint 与阈值共享 validation，未做嵌套验证；需要更精细的无偏选型估计时另划开发/校准集。

test 的 95% 区间通过整个 prompt/会话组 bootstrap 得到，固定决策阈值，不在每次 bootstrap 中重新优化。默认 300 次用于快速运行，论文最终可把 `evaluation.bootstrap_repeats` 提高到 2000。它是测试样本不确定性，不覆盖训练随机性、数据域偏移或阈值选择方差。

所有 operating points 由 validation 固定后才报告 test。重复试验时只用 validation 选结构和阈值；若长期反复查看同一 test 并据此设计下一轮，最终需另保留未使用的 held-out 数据/目标后端 trace。

不把类别比例匹配改名为 calibration。真正温度校准可按 Guo et al. 另加独立校准数据；v1 没有实现该步骤。
