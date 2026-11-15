# 数据与完整运行流程

本包提供原始输入、token IDs、标签和原 train/validation/test 划分，以及已经训练好的原 1D/2D 探针（各自包含配套 U 和 W）。hidden 缓存、预计算均值和大模型由使用者准备；直接测试可复用包内模型，无需准备梯度或重新训练。权重位于 `../prism_slot_probe/models/`，默认加载方法见主 README。

## 数据集

| 目录 | 场景 | 探针目标 | train | validation | test | 标签来源 |
|---|---|---|---:|---:|---:|---|
| `original/1d` | 1D | LEFT/RIGHT | 6239 | 3119 | 3104 | 模型当轮回答 |
| `original/2d` | 2D | NE/NW/SE/SW | 6174 | 3120 | 3054 | 模型当轮回答 |
| `positive_control/1d` | 1D | LEFT/RIGHT | 1560 | 780 | 780 | 显式布局 |
| `positive_control/2d` | 2D | LEFT/RIGHT | 1560 | 780 | 780 | 显式布局，仅水平关系 |

计数是一行一条关系，不是独立世界数。每个数据集的 unit 数均为 36/18/18，同 unit 的相关轨迹始终处于同一 split。原始数据和正控沿用对应 unit 的同一划分，不能把其中一套的测试 unit 加入另一套的训练集。

1D 原数据保留 576 条 pairwise 轨迹，18 条缺失关系不进入监督行。2D 沿用第一版完整轨迹标准，共 574 条；原 train/test 各一条不完整的 12 对象轨迹未纳入。后续调参没有改变这批数据与划分。正控每个场景维度有 144 条 reveal 来源分支，多个单 pair 问句仍按来源分支分组。

每个数据集每个 split 的文件为：

- `queries.json`：有序的监督行，含 `unit_id`、`trajectory_id`、`call_id`、`a_slot`、`b_slot`、`label`、`answer_position`、原对象名单及必要索引。
- 原数据的 `trajectories.jsonl.gz`：一行一条原对话，含 `trajectory_id`、`unit_id`、`split`、`metadata`、`turns`、`excluded_queries`。保留原文本、thinking、prompt 与生成 token IDs。
- 正控的 `samples.jsonl`：一行一个独立单 pair 输入，含 `messages`、完整布局、监督目标、JSON 前缀、生成设置及精确 `input_ids`；`call_id=sample_id`。

每维的 `export_metadata.json` 和根 `manifest.json` 记录来源、格式、计数与文件 SHA256。来源路径是 PRISM 内的相对追溯标识，运行不依赖原仓库。包内没有旧版正控、预测结果或实验调参记录。

## 1. 安装与选择数据

在解压后的代码包根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m prism_slot_probe check
```

该命令加载两套真实预训练权重，用合成 hidden 检查推理流程，无需骨干。下文以 `original/1d` 为例；其他三个目录使用同一流程。保留原 split，不按关系随机重新划分。

## 2. 用自己的骨干环境提取 hidden

原设置为冻结 Qwen3.8-27B，revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`，取 **零基 decoder block 35 的输出**，hidden 维度 5120。模型需处于 eval 模式。模型加载及前向适配由使用者实现；需保证得到的是该 block 的 token 输出，不要把 embedding 状态或层输入错当作层输出。重新提取时保持对应模型、tokenizer 和前向设置。

原始数据中，按 query 的 `trajectory_id` 找轨迹，按 `assistant_turn_index` 找 `turns` 中的 assistant 轮次：

```python
raw = trajectory["turns"][query["assistant_turn_index"]]["raw_payload"]
input_ids = raw["prompt_input_ids"] + raw["generated_token_ids"]
```

所有有监督关系的调用均附有精确 `prompt_input_ids`。同一 `call_id` 可有多个 query，它们共享一次前向。实际只需取 `input_ids[:max_answer_position]`，其中 `max_answer_position` 是该调用所有 query 的最大 `answer_position`，以保留所需全部前缀状态。不要重新 tokenize 原文本来猜答案位置。早先 query 的答案可能出现在后续 query 的上下文，这是原数据本身的条件。

正控直接使用 `samples.jsonl` 的 `input_ids`，它已经包含 chat template 和无标签 JSON 前缀，恰好截止于关系答案前；`answer_position == len(input_ids)`。其设置为 `enable_thinking=false`，不应再追加 `target_response` 或标签字段。输入中的完整布局是正控任务定义的一部分。

将每次调用的 hidden 存为 `.npy`，形状 `[T,5120]`。支持浮点数组，或原始 BF16 位模式 `uint16` 数组。建立 `hidden_index.json`：

```json
{
  "queries.json 中某个真实 call_id": {
    "path": "hidden/call_00001.npy",
    "hidden_offset": 0
  }
}
```

只测试时索引覆盖 test 的所有调用即可。重新训练时需覆盖 train/validation/test。`path` 相对于索引文件所在目录，也支持绝对路径。`hidden_offset=k` 表示缓存首行对应完整输入第 k 个 token；完整序列使用 0。仅保存生成部分时，k 为 prompt token 数。`answer_position` 始终用完整输入的绝对零基坐标，不能随裁剪改变。

## 3. 计算答案前 W4 均值

```bash
python examples/prepare_features.py --dataset original/1d --split test \
  --hidden-index /path/to/hidden_index.json --output prepared/original_1d
```

脚本按 `call_id` 读取缓存，在每个答案位置 p 取 `[p-4,p)`，先解码／转 float64，再求均值。它不包含当前答案、不补短窗、不改变 query 顺序；缺缓存、维度不符或短窗口会报错。输出目录必须尚不存在。

生成目录包含 `features.json` 和 `test/means.npy [N,5120]` + 原 `test/queries.json`。这些是运行者本地生成的输入，不是包内预计算数据。要准备三个集合，省略 `--split test`（默认 `--split all`）。

随后直接测试，默认自动选匹配的包内权重：

```bash
python -m prism_slot_probe evaluate --features prepared/original_1d
```

此流程不会重新训练。2D 使用 `original/2d` 和其准备目录。正控也可用相同命令；默认评估原探针的冻结迁移，正控 2D 自动只读原 2D 的 x 轴。要重新拟合则继续下面的可选流程。

底层方法也可单独使用：

```python
from prism_slot_probe import window_means

means = window_means(hidden, answer_positions, window_size=4, hidden_offset=0)
```

## 4. 可选：准备自己的固定投影基 U

直接测试或复用原 U 重新拟合时，跳过本节。原方法分别为 1D 和 2D 构造 `[5120,512]` 梯度子空间，已随两个模型分发。可通过 `load_pretrained(1).basis` 或 `load_pretrained(2).basis` 获取；两者不能混用。同场景维度的正控复用对应原训练集的 U。要构造自己的新 U，只能使用训练梯度，不能使用验证／测试梯度。

需要从头构造时，在自己的冻结模型上取得训练梯度：

- 1D：答案前一位置的 `logit(RIGHT) - logit(LEFT)` 对 L35 源 hidden 求导。
- 2D：水平 margin 为 `LSE(NE,SE)-LSE(NW,SW)`；垂直 margin 为 `LSE(NE,NW)-LSE(SE,SW)`，分别求导。
- 原方法源 token 来自训练集当前轮 thinking 的 early/middle/late 三段，每段最多四个，排除名字、方向词、数字和特殊 token；保持采样规则在评估前固定。本包提供梯度到 U 的方法接口，不包含历史 tokenizer 筛选与模型反向采集编排。

将每条梯度对应的 unit ID 保存为 JSON 字符串数组。1D 梯度形状 `[M,5120]`；2D 为 `[2,M,5120]`，两轴第 i 行对应同一个 unit ID：

```python
import json
import numpy as np
from prism_slot_probe import gradient_basis

gradients = np.load("train_gradients.npy", allow_pickle=False)
with open("gradient_unit_ids.json", encoding="utf-8") as stream:
    unit_ids = json.load(stream)
basis = gradient_basis(gradients, unit_ids, rank=512)
np.save("U_1d.npy", basis, allow_pickle=False)  # 2D 单独保存 U_2d.npy
```

该函数按 unit 等权计算未中心化的梯度二阶矩。2D 两轴分别除以二阶矩 trace 后等权合并，再取最大特征值方向。输入梯度的数值秩必须至少为 512。

## 5. 可选：重新训练、保存并统计

```bash
python examples/prepare_features.py --dataset original/1d \
  --hidden-index /path/to/all_1d_hidden_index.json --output prepared/train_original_1d
python examples/train_data.py --dataset original/1d \
  --features prepared/train_original_1d --output original_1d.npz
```

脚本默认从包内模型取得匹配场景维度的 U，核对数据身份与原 query 顺序，检查 unit 没有跨 split，仅使用 train 拟合，保存自包含 U/W 的新模型，再输出 validation/test 的统计。使用自己的 U 时另加 `--basis /path/to/U.npy`。不搜索参数。固定 λ：原 1D 为 `0.001`，原 2D 为 `0.0001`，两组正控为 `0.0001`。原 2D 使用现有正式配置，数据与第一版 λ=0.001 的训练数据相同。

正控 2D 重新训练时使用 `--dataset positive_control/2d` 和该组准备好的三个集合特征。脚本默认复用原 2D U，使用 **一轴头**，因为标签仅问 LEFT/RIGHT。这会生成新的正控头，与默认直接测试原探针的冻结迁移不同。可用 `python -m prism_slot_probe evaluate --features ... --weights 新模型.npz` 测试新头。

Python 入口为 `load_dataset → validate_splits → fit_probe → evaluate`，详见主 README。统计包括 micro、trajectory-macro、unit-macro；原 2D 的 joint 必须两轴同时正确。原始数据统计的是与模型回答的一致率，正控统计的是相对显式布局的正确率。
