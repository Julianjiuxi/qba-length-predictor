# QBA 调度接口契约 v1

本仓库独立于 `qba-llm-serving / llm_in_queuing`。输出供真实预测器回放使用，不修改引擎常量，不替换当前引擎中的工作负载生成代码。

## 导出字段

| 字段 | 含义 |
|---|---|
| sample_id / group_id | 数据样本与防泄漏分组标识 |
| input_len / output_len | 原始计数 tokenizer 下的 prompt/answer tokens |
| L_star / L_hat | 0=short，1=long |
| true_label / predict_label | `short` / `long`，对应当前 Request 字段 |
| long_probability | 当前 checkpoint 的 long 分数，未承诺已校准 |
| run_id / dataset_id | 预测运行与数据版本 |
| arrival_time（可选） | 仅在源数据提供时保留；没有则不自动合成 |

同名 `.meta.json` 保存 CSV SHA256、回答 cutoff、决策阈值、版本以及未计入预测成本的声明。导出时核验测试 CSV 哈希与标签一致性，不导出 prompt/response 文本。

## 当前引擎的关键接入点

已检查本地 `LLM_in_Queuing_public/src/llm_in_queuing/types.py` 与 `workload.py`：

- `Request` 使用 `prompt_len`、`answer_len`、`true_label`、`predict_label`。
- `_assign_labels()` 按当前 workload 的输出长度重新求分位点，并根据混淆概率随机生成预测标签。

因此接入实例预测器时，必须**直接使用导出的真实/预测标签，绕过 `_assign_labels()`**。把误判率填回 TN/TP/FN/FP 只是在重建人工错误实验，会丢掉真实错误与长度、prompt 的相关性。

对齐映射：`prompt_len=input_len`，`answer_len=output_len`，标签从 CSV 字符串列赋值。到达过程若需 Poisson 重放，单独固定 seed/到达率；所有调度策略与 oracle/人工误判/真实预测器场景必须共用同一批请求和到达序列。

## 不应混淆的实验

1. **预测效果回放**：用真实逐请求标签，先忽略预测开销，隔离错误结构对调度的影响。
2. **人工错误匹配**：在同一批 P/D 请求上按相同条件误判率重采样，比较真实错误相关性。
3. **端到端净收益**：加入预测服务的延迟与排队。batch1 时间可以用于独立资源假设下的初步敏感性分析，不能替代共 GPU 竞争或预测服务队列建模。

不要在 test workload 上重算 Q85 以强行得到 85/15；部署时真实标签应由训练 cutoff 冻结定义。若理论实验必须重新定义 p=.85，应另列为工作负载构造实验，而不是声称等同于部署预测器。

缩放 P/D、长度 cap、不同 tokenizer 会改变标签事件或服务需求；必须记录映射。默认导出保持原始长度和训练标签，不悄悄转换为引擎中的 token_scale。

## 有限请求兼容层

`qba_predictor.scheduler_bridge` 提供 `read_scheduler_export`、`prepare_replay`、`make_request_heap`、`run_existing_engine`。前三者负责验证导出和建立请求；最后一个调用独立 QBA checkout 的现有 `simulator.run`。兼容层临时替换工作负载入口，调用后恢复；QBA 源码不变。

`scripts/smoke_scheduler_bridge.py` 将同一小批请求顺序交给 FCFS 与 QBA，并核验完成数量、长度、标签、到达时间均保持一致。只支持主线程串行执行；可用独立进程并行，不支持线程并行。当前仅支持有限请求回放，未实现稳态裁剪与预测服务排队。

**验收边界**：接口 smoke 可证明逐请求标签进入既有调度引擎；小样本 smoke 指标不作为调度收益证据，更不代表计入预测成本后的端到端净收益。三 seed 计划与操作说明见 [SEED_STUDY.md](SEED_STUDY.md)。
