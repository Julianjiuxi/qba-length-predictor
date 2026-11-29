# 云端资产与数据验收 — 2026-11-30

独立预测器仓库完成预训练资产下载与新的 LMSYS 50k 数据准备；未启动正式训练。

## 数据结果

- 官方 LMSYS 固定版本：`200748d9d3cddcc9d782887541057aca0b18c5da`。
- 扫描 1,000,000 条会话，其中 998,493 条满足有效首轮 user/assistant 条件；固定哈希抽样 50,000 条。
- Qwen3-8B tokenizer 固定版本：`b968826d9c46dd6066d109eabc6255188de91218`，不应用模板、不加 special tokens、不截断。
- target_model 为 LMSYS 原始混合模型，Qwen 仅提供长度计数口径。
- train-only Q85 阈值：**371.0 tokens**；标签采用严格大于。

| Split | Rows | Long ratio |
|---|---:|---:|
| train | 35646 | 0.149806 |
| validation | 4924 | 0.156174 |
| test | 9430 | 0.158749 |

- 数据 ID：`36b4a297239874530117e333e40753a535f37b9af39b2651328c96a0272fd6a3`。
- 处理代码 SHA-256：`fe0dcf191eff2483f460a83525e5113ae00468bd9c6cd211611df7c4e79020c4`。
- 全部资产大小和 SHA-256 复核通过；prepared 文件哈希、训练集分位点、标签、两类覆盖及跨集合样本/会话/组/规范化 prompt 无交集均通过。
- 原始 50k 抽样成员未知，本数据集为明确版本的新子集。
- 详细聚合记录见 [lmsys_50k_q85_v1.json](lmsys_50k_q85_v1.json)，不含原始对话。

## 环境与检查

- Python 3.11.18；PyTorch 2.6.0+cu124；Transformers 4.57.1；PyArrow 19.0.1。
- GPU 驱动报告 RTX 4080 SUPER，32760 MiB 显存。
- DeBERTa base/small 固定权重下载与上游 LFS SHA-256 校验通过；两个完整预训练骨干均通过 CUDA BF16 前向检查。二分类 head 尚未训练。
- 修复概率 CSV 精度和 nextafter 冻结阈值边界问题；保留哈希及标签一致性检查。
- 完整仓库测试 **31/31 通过，无跳过**；既有 CUDA 微型 BERT/DeBERTa 端到端检查 4/4 通过。

## 云端路径

```text
/root/autodl-fs/Codex/qba-length-predictor/
  models/deberta-v3-base/
  models/deberta-v3-small/
  models/qwen3-8b-tokenizer/
  data/raw/lmsys-chat-1m/
  data/lmsys_50k_q85_v1/prepared/
  configs/cloud_local/
```

激活：`source /root/autodl-fs/Codex/predictor-setup/activate.sh`。下载和验证日志保存在同一 setup 目录。
数据和模型不进入 Git。数据准备时的基线为 `7165f92`，工作树包含本次脚本；上述处理代码哈希将数据绑定到提交中的实际实现。
