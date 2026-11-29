# LMSYS 50k 数据准备

本流程构建新的、可复现的 LMSYS 首轮问答子集。合作者原 50k 文件的抽样成员与长度 tokenizer 版本未知，因此不能把本子集称为原数据的逐行复现。

## 固定资产

`configs/asset_versions.json` 固定数据、DeBERTa base/small 和 Qwen3-8B tokenizer 的仓库 commit。`scripts/download_assets.py` 下载指定文件，检查大小及 SHA-256；LFS 文件同时与上游公布的 SHA-256 比较。下载清单存放在资产目录的 `download_manifest.json`。

模型和 tokenizer：

```bash
python scripts/download_assets.py --kind models --out models
```

这里下载 Qwen 的 tokenizer，不下载或运行 Qwen 生成模型。DeBERTa 权重是预训练骨干；二分类 head 尚未训练。

[LMSYS 官方数据](https://huggingface.co/datasets/lmsys/lmsys-chat-1m)需要账户已取得访问权限。使用该账户登录 HF，或通过 `--token-file` 指定本机凭据文件：

```bash
python scripts/download_assets.py --kind dataset --out data/raw/lmsys-chat-1m --token-file /secure/path/hf_token.txt
```

数据认证固定发送到 `https://huggingface.co`。环境中的 `HF_ENDPOINT` 只会影响公共模型下载，不会把数据 token 发给镜像。网络不通时，可在已授权且能连接官方服务的机器上执行下载，再整体复制数据目录和清单；云端处理前会重新检查文件哈希。

## 抽取和计数规则

`configs/lmsys_50k_recipe.json` 固定抽样与切分参数：

- 扫描全部六个训练 Parquet 分片。仅接收以非空 user 消息、非空 assistant 消息开头的会话；不从会话中间抽取孤立问题。
- 每个会话最多取首轮一对问答。重复的有效 conversation_id 报错。
- 按 `SHA256(str(seed) + NUL + conversation_id)` 排序，取最小的 50,000 个哈希；seed=42。抽样不依赖回答长度，不做语言、模型或额外内容筛选。
- query 保留第一条用户消息的原文，不包含回答、后续轮次或补写的 system prompt。
- 使用固定 Qwen3-8B tokenizer 对 query 和原 assistant response 分别计数；不应用 chat template，不添加 special tokens，不截断。
- response 来自 LMSYS 原来的混合模型。Qwen 仅定义计数口径，不能将这些回答称为 Qwen 生成结果，也不能将重分词计数等同于各原模型的原生生成 token 数。

原后端的具体模型 revision、解码设置及回答截断上限未提供，记录为未知。这会限制跨后端和对真实服务长度的解释。

## 一次性处理

安装 `requirements-cloud.txt`，或安装项目的 `data` extra。然后在仓库根目录运行：

```bash
python scripts/prepare_lmsys.py \
  --source data/raw/lmsys-chat-1m \
  --tokenizer models/qwen3-8b-tokenizer \
  --config configs/cloud_local/q85_baseline.json \
  --out data/lmsys_50k_q85_v1
```

`configs/cloud_local` 使用已下载的相对模型目录，`configs/cloud_pinned` 保留上游模型名称与 commit。六个训练配置共享同一个 prepared dataset；切换模型或训练 seed 时不重新划分数据。

输出包括：

- `full_training.csv`：抽样后的原 prompt/response、原模型/语言/会话来源和重新计算的长度。
- `prepare_config.json`：包含完整来源和计数规则的展开配置。
- `prepared/train.csv`、`validation.csv`、`test.csv`：用于训练的表，不包含 response。
- `prepared/manifest.json`：数据 ID、文件哈希、实际样本数及长类比例。
- `data_report.json`：抽样审计、来源资产清单、代码哈希、模型/语言分布和验证结果。

沿用项目按重复规范化 prompt 和会话 ID 的连通组切分，组比例为 70%/10%/20%，切分 seed=42。行数比例可能略有差异。Q85 长度阈值只用 train 的 output_len 计算，标签为严格大于该阈值。处理脚本检查文件哈希、样本/会话/组/规范化 prompt 无跨集合重叠，以及三个集合的标签和两类覆盖。

已有非空输出目录会拒绝覆盖。`data/`、`models/` 和运行产物均不进入 Git；公开记录仅保留配置、代码和汇总统计。不要提交原始对话、凭据或权重。

## 验证与后续训练

```bash
python -m pytest -q
python -m qba_predictor train \
  --prepared data/lmsys_50k_q85_v1/prepared \
  --config configs/cloud_local/q85_baseline.json \
  --out runs/lmsys_q85_baseline_seed42 --device cuda
```

数据准备不会启动训练。合成数据测试和预训练骨干 GPU 前向检查不构成真实预测精度结果。
