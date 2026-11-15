# PRISM 槽位探针：代码、数据与预训练权重

> 匿名发布版：每个 NPZ 按字节分成四个 `.bin` 片段，以满足托管单文件限制。
> `load_pretrained` 会自动校验片段与完整 NPZ 的原始 SHA256 并在内存中加载，无需手工合并。
> 下文 `1d.npz` / `2d.npz` 表示完整模型；它们在本仓库中的存储形式为同名 `.part-000.bin` 等片段。
> 直接调用 `SlotProbe.load` 需先按 manifest 顺序合并片段；默认使用 `load_pretrained` 即可。

本包包含最小槽位探针代码、原 1D/2D 和最新 canonical A/B positive control 数据，以及**已经训练好的 1D、2D 两套探针权重**。每套模型均自带配套的梯度投影基 U，可以直接加载预测，无需先训练或重建 U。

数据保留原 train/validation/test 划分、文本、token IDs 和标签。真实 hidden 由使用者从冻结骨干提取；包内提供计算答案前四 token 均值的脚本。完整数据格式及骨干接入步骤见 [data/README.md](data/README.md)。

## 1. 解压、安装、检查权重

进入解压后的 `prism_slot_probe` 目录（本文件所在目录），逐行执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m prism_slot_probe check
```

需要 Python ≥3.10，安装依赖为 NumPy、SciPy。`check` 自动找到两套模型、校验文件哈希，并用合成 hidden 跑预测；两套模型均显示 `"status": "ok"` 即可。此步无需大模型或 GPU，验证的是实际预训练权重的加载和推理流程；合成输入不用于报告真实数据准确率。直接运行 `python -m prism_slot_probe` 也会执行同样检查。

## 2. 准备自己的 hidden，直接测试

先按 [data/README.md 第 2 步](data/README.md#2-用自己的骨干环境提取-hidden) 准备 L35 hidden 缓存和 `hidden_index.json`，再运行以下命令。只测试时只需准备 test 集缓存。

**原 1D 测试**：

```bash
python examples/prepare_features.py --dataset original/1d --split test \
  --hidden-index /path/to/1d_hidden_index.json --output prepared/original_1d
python -m prism_slot_probe evaluate --features prepared/original_1d
```

**原 2D 测试**：

```bash
python examples/prepare_features.py --dataset original/2d --split test \
  --hidden-index /path/to/2d_hidden_index.json --output prepared/original_2d
python -m prism_slot_probe evaluate --features prepared/original_2d
```

把 `/path/to/...` 换成自己的缓存索引路径。`prepare_features.py` 严格计算答案前 `[p-4,p)` 的 float64 均值，保留原 query 顺序；输出目录须为新目录。`evaluate` 从 `features.json` 自动识别 1D/2D，默认加载包内匹配权重，默认评估 test；无需手填权重路径、U 路径或调用训练。

终端输出 `metrics`（关系数、正确数、micro、trajectory-macro、unit-macro、各轴准确率）。准确率为 0–1，2D 顶层指标要求两轴同时正确。需要保存逐题预测和统计时：

```bash
python -m prism_slot_probe evaluate --features prepared/original_1d \
  --output predictions_1d.json
```

`--output` 不能覆盖已有文件。可用 `--split validation` 测试已准备好的验证集，或用 `--weights my_probe.npz` 指定自己训练的模型。

使用与原缓存一致的 hidden 时，原测试基准为 1D **2590/3104（83.44%）**、2D joint **2598/3054（85.07%）**。新骨干环境提取的 hidden 需要自行校准；仅安装成功不代表已复现该准确率。

## 3. 权重位置与 Python 加载

| 文件（相对于本目录） | 内容 | 输出 |
|---|---|---|
| `prism_slot_probe/models/1d.npz` | 原 1D 的 U `[5120,512]`、W `[1,512,12]`，λ=0.001 | LEFT/RIGHT |
| `prism_slot_probe/models/2d.npz` | 当前正式 2D 的 U `[5120,512]`、W `[2,512,12]`，λ=0.0001 | NE/NW/SE/SW |

两套模型均为零基 decoder block 35、答案前 W4、G512、12 槽。模型来源、版本、形状与 SHA256 位于 `prism_slot_probe/models/manifest.json`。模型文件中有实际矩阵，无指向原实验目录的链接。默认路径相对安装包定位；移动源码目录、从其他工作目录调用、普通 pip 安装后均可加载。

```python
from prism_slot_probe import load_pretrained, load_dataset, evaluate

probe = load_pretrained(1)  # 2D 改为 2；自动加载模型内的 U 和 W
test = load_dataset("prepared/original_1d/test/means.npy",
                    "prepared/original_1d/test/queries.json")
prediction = probe.predict(test)
print(prediction.labels)       # [N]
print(prediction.scores)       # [N,D]，x、y 轴顺序，分数不是概率
print(evaluate(test, prediction))
```

需要显式文件路径时可用 `SlotProbe.load("prism_slot_probe/models/1d.npz")`；默认推荐 `load_pretrained`。

## 4. Positive control 怎么测试

目录仍为 `positive_control/1d`、`positive_control/2d`，用各自 hidden 索引运行相同准备流程：

```bash
python examples/prepare_features.py --dataset positive_control/2d --split test \
  --hidden-index /path/to/positive_2d_index.json --output prepared/positive_2d
python -m prism_slot_probe evaluate --features prepared/positive_2d
```

默认测试的是**原探针冻结迁移到正控数据**，不会在正控上重新训练。正控 1D 使用原 1D 头；正控 2D 的标签仅问 LEFT/RIGHT，代码自动取原 2D 模型的 x 轴头，保留其配套 U。这些结果不等同于在正控训练集重新拟合后的准确率。

## 5. 可选：重新训练

仅直接测试时跳过本节。重新拟合时，准备三个集合的 hidden，然后省略 `--split test` 来生成全部特征：

```bash
python examples/prepare_features.py --dataset original/1d \
  --hidden-index /path/to/all_1d_hidden_index.json --output prepared/train_original_1d
python examples/train_data.py --dataset original/1d \
  --features prepared/train_original_1d --output my_probe_1d.npz
```

训练脚本默认复用包内匹配场景维度的 U，仅在 train 上拟合，随后输出 validation/test 统计；不搜索参数。原 1D λ=0.001，原 2D 和两组正控 λ=0.0001。要使用自己的训练集构造的 U，加 `--basis /path/to/U.npy`。从梯度构造新 U 的方法见数据 README 第 4 步。正控 2D 重新拟合时同样使用一轴头。

## 核心接口与计算约定

| 文件 | 用途 |
|---|---|
| `prism_slot_probe/data.py` | 数据读取、对象槽位、窗口均值、split 校验 |
| `prism_slot_probe/probe.py` | 梯度到 U、共享槽位 Logistic 训练／预测、模型保存／恢复 |
| `prism_slot_probe/statistics.py` | micro、trajectory-macro、unit-macro 与各轴统计 |
| `prism_slot_probe/pretrained.py` | 默认权重加载及数据集到模型的映射 |
| `prism_slot_probe/cli.py` | 检查权重与直接评估命令 |

输入是 float 或 uint16 BF16 位模式的 hidden。先转 float64，再按 `[p-4,p)` 求均值；不含当前答案，不补短窗。`hidden_offset` 表示裁剪缓存首行的绝对 token 位置。均值形状 `[N,5120]`；query 行必须与均值行同序。

槽位按每场景**原始 objects 名单顺序**寻址，不按字母或空间位置重排。`object_slots` 可将对象名对映射到槽号；A 与 B 必须不同。

核心公式为 `z = mean(hidden) @ U`、`slots = z @ W`、`score(A,B) = slots[A] - slots[B]`。无截距、特征中心化或标准化。1D 分数非负为 RIGHT；2D x 非负为东、y 非负为北，组合成 NE/NW/SE/SW；零分归正方向。

训练使用 L2 Logistic 损失、Helmert 槽位约束和 float64 CPU L-BFGS-B。训练权重及 unit-macro 均按 unit → trajectory → query 层层等权。原标签为模型当轮回答，准确率表示回答一致率；正控标签为输入中的显式布局，准确率表示相对该布局的正确率。

## 常见问题

| 问题 | 处理 |
|---|---|
| `No module named prism_slot_probe` | 在本 README 所在目录用当前 Python 执行 `python -m pip install -e .`。 |
| 找不到 `models/1d.npz` / `2d.npz` 或哈希不符 | 重新完整解压本版代码、数据与权重包，再安装。 |
| 找不到 `features.json` / `means.npy` | 先按第 2 节用自己的 hidden 运行 `prepare_features.py`。 |
| 缺少某个 call 的 hidden | 将该 split 全部 query 的 `call_id` 对应缓存写入索引。 |
| short window / 位置越界 | 检查 `answer_position` 的绝对位置和 `hidden_offset`，不能把生成部分位置当完整序列位置。 |
| 输出已存在 | 换一个新的目录或文件名。 |

## 接口测试

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

`python examples/minimal.py` 另提供无大模型的合成训练示例。源码提取自 PRISM 正式共享槽位方法，采用 MIT 许可，见 `LICENSE`。
