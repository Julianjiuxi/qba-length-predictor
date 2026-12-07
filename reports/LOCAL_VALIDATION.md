# v0.1.0 本地验收记录（历史）

本文件记录初版验收当时的边界。此后三 seed Q85 训练和调度接口检查已经完成，见 [当前结果](../docs/RESULTS_Q85.md)；0.1.1 的工程验证见 [PUBLICATION_CHECKS.md](PUBLICATION_CHECKS.md)。下列“尚未验证”列表应按历史日期阅读。

日期：2026-11-30。以下是工程验证，不是正式 Q85 预测性能实验。

## 已通过

- **24 个 pytest 用例全部通过**，最终一轮耗时约 85 秒；机器可读结果见 `local-tests.xml`。
- Ruff 静态检查与格式检查通过；Python 模块编译通过。
- Editable 构建、安装及 `qba-predictor --version` 验证通过，版本为 0.1.0。
- 普通 wheel 构建与独立安装通过，命令入口及导入路径已核验；发布目录包含 wheel。
- 全部 7 个配置可加载，未知配置字段会拒绝执行。
- 原 ZIP 的 9,999 条预测已核对标签边界、三个阈值及混淆指标，结果为 **Q70 历史证据**，见 `legacy_q70_audit.json`。

## 测试覆盖的实质行为

1. Q85 回答 cutoff 仅取 train；同 prompt/会话的连通组不跨 split。
2. 数据/manifest/模型/决策被更改后能够检测，不会静默混用。
3. 并列分数和 0/1 端点的精确阈值扫描与直接计数一致。
4. 两类误判方向、缺失类别的 null 语义、长度加权误判指标正确。
5. 约束不可行时有显式结果，test 标签改变不影响验证集选择的决策。
6. group bootstrap 可复现；不是把重复 prompt 当成独立样本。
7. 输入长度和 TF-IDF 两种基线可训练、保存、重载、预测、计时和导出。
8. 修改回答文本、回答长度或真实标签不改变预测器的输入特征/分数。
9. **随机小型 BERT 与 DeBERTa-v2 架构**完成两轮训练、类别加权、梯度 checkpointing、非整除梯度累积、保存重载与导出。
10. 新 Python 进程经正式 CLI 加载两类小模型，分数与保存的测试分数一致（容差 1e-6）。

DeBERTa-v3 在 Transformers 中使用 DeBERTa-v2 模型实现；这里的小模型用于验证结构和训练路径。测试 tokenizer 是离线构造的 BERT tokenizer，**没有验证真实 DeBERTa SentencePiece 权重/词表下载**，也没有把随机小模型的 accuracy 当成研究结果。

## 环境与兼容性

- Windows、Python 3.10.11。
- torch 2.10.0+cpu、Transformers 4.57.1、NumPy 1.26.4、pandas 2.1.2、scikit-learn 1.7.2。
- 测试模型和数据均在本地生成，不下载真实 checkpoint。
- 本机 torch 在 NumPy 之后加载会发生 DLL 初始化错误；神经训练/推理入口已经调整导入顺序，新的独立进程测试通过。
- 本机工具临时路径含花括号，触发 setuptools 路径插值错误；安装验证改用仓库内 `.cache/build-tmp` 后通过。普通云端 `/tmp` 路径不涉及这个工具环境问题。
- 测试有 7 条来自已安装 PyTorch 的 `torch.jit.script` 弃用警告，不影响测试通过。

## 尚未验证

- 完整语料的 DeBERTa Q85 训练、真实模型/词表下载。
- requirements-cloud.txt 对应的 Linux/CUDA 组合与 GPU 混合精度。
- 在真实数据上候选方案是否优于基线，以及跨域/跨模型泛化。
- 实际 GPU 推理延迟、共 GPU 资源竞争和端到端 QBA 净收益。
- 本地原调度引擎的直接实例预测接入；本版本只完成独立导出契约。

正式性能结论必须来自云端重新训练和复现。优先遵循 `docs/CLOUD_RUNBOOK.md` 建立冻结数据与 Q85 基线，再跑消融。
