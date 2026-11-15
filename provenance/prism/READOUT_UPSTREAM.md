> Historical interface documentation. For the current bundled weights and data,
> see `../../runtimes/prism_slot_probe/README.md`. Origin identifiers are withheld for review.

# 1D / 2D 关系读出

从历史实验中提取的冻结读出接口。读出已有 hidden 缓存只需要 NumPy；只有从骨干提取新 hidden 时才导入 PyTorch。代码不导入实验 runner，不加载训练数据，不重新拟合。

当前两套模型各自使用独立的 G512 投影基：

| 配置 | 1D | 2D |
|---|---|---|
| 模型 ID | `answer_pre__gradient512__w4` | `gradient512__answer_pre_w4__lambda0.0001` |
| 骨干 / 层 | Qwen3.8-27B，零基 decoder block 35 输出 | 相同 |
| 输入 | 答案前四 token 的 hidden，5120 维 | 相同 |
| 投影 | `U: (5120,512)` | 独立的 `U: (5120,512)` |
| 槽位权重 | `W: (512,12)` | `Wx, Wy: (512,12)` |
| 输出 | `LEFT / RIGHT` | `NE / NW / SE / SW` |

接口中的轴顺序固定为 x、y。分数是 A 槽减 B 槽；x 非负表示 A 在 B 右侧，y 非负表示 A 在 B 上方。零分按正类处理，即 1D 为 RIGHT，2D 两轴均为零时为 NE。分数不是概率。

**新 clone 的环境配置**

代码要求 Python >= 3.10。已记录验证环境为 Python 3.12.11、NumPy 2.3.3；建议使用该组合复核缓存读出。以下命令从仓库根目录执行，使用自己新建的虚拟环境，不依赖原机器的 `.venv` 符号链接。

只读已有缓存时可以不安装整个项目：

```bash
git clone <anonymous-review-repository-url>
cd PRISM
python3.12 -m venv .venv-readout
source .venv-readout/bin/activate
python -m pip install 'numpy==2.3.3'
python -m prism_readout --help
```

这条路径直接从仓库根目录导入 `prism_readout`，运行时不需要 Torch 或 Transformers，也不会安装 `prism-readout` 命令。若使用 Python 3.10，应改用兼容该 Python 版本的 NumPy（包声明最低为 1.24），不能照搬上述 NumPy 2.3.3 固定版本。

需要安装命令行入口、运行捕获测试或接入骨干时，在已激活的虚拟环境中安装完整项目：

```bash
python -m pip install -e '.[readout,dev]'
prism-readout --help
```

该命令会安装主项目依赖 **Torch、Transformers**，以及 NumPy 和 pytest；它不是仅 NumPy 的安装方式。GPU 环境需结合目标机器的驱动、CUDA 和骨干支持配置。历史 27B 测量记录为 Python 3.12.11、Torch 2.8.0、Transformers 5.16.1；这是原机器环境记录，不代表上述通用安装命令会得到同一环境，也不保证任意 CUDA 环境可复现。模型加载前可运行 `python -c "from transformers.models import qwen3_5"` 检查架构是否可用。

**权重需要单独复制**

本分支提交代码、文档、测试与验证记录，**不分发训练权重、hidden 缓存或 27B 骨干**。两个便携 bundle 共约 40 MiB，位于原机器的 `outputs/readout_models_20261105/1d/` 和 `outputs/readout_models_20261105/2d/`；`outputs/` 被 Git 忽略，新 clone 中不会出现。请从已有机器分别复制整个目录，保留各自的 `basis.npy`、`weights.npy`、`metadata.json`，然后使用 `load_bundle` 或 CLI 的 `--bundle`。

`load_pretrained` 和 `export --dimension` 只适用于仍保留历史 `outputs/` 源文件的机器。新 clone 即使安装成功，也不能凭模型 ID 自动下载或重建这些权重。下面的合成 smoke 不需要任何历史文件。

**无权重 smoke：同时验证 Python 和 CLI**

在仓库根目录、已激活的轻量环境中运行。此例自行构造两个槽位的简单读出，不代表训练模型的准确率；所有临时文件在结束后自动清理，可重复执行。

```bash
python - <<'PY'
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from prism_readout import RelationReadout, export_bundle, load_bundle

basis = np.eye(2, dtype=np.float64)
weights = np.array([[[1., -1.], [0., 0.]],
                    [[0., 0.], [1., -1.]]])
reader = RelationReadout(basis, weights, window_size=4, model_id="synthetic-smoke")
hidden = np.tile([2., 3.], (4, 1))
result = reader.read_hidden(hidden, [4], [0], [1])
assert result.labels.tolist() == ["NE"]
np.testing.assert_array_equal(result.scores, [[4., 6.]])

with tempfile.TemporaryDirectory(prefix="prism-readout-smoke-") as tmp:
    folder = Path(tmp)
    export_bundle(reader, folder / "bundle")
    restored = load_bundle(folder / "bundle")
    np.testing.assert_array_equal(restored.weights, reader.weights)
    np.save(folder / "hidden.npy", hidden)
    (folder / "queries.json").write_text(json.dumps([
        {"query_id": "smoke", "answer_position": 4, "a_slot": 0, "b_slot": 1}
    ]), encoding="utf-8")
    subprocess.run([
        sys.executable, "-m", "prism_readout", "predict",
        "--bundle", str(folder / "bundle"),
        "--hidden", str(folder / "hidden.npy"),
        "--queries", str(folder / "queries.json"),
        "--output", str(folder / "prediction.json"),
    ], check=True)
    prediction = json.loads((folder / "prediction.json").read_text())[0]
    assert prediction["prediction"] == "NE"
    assert (prediction["score_x"], prediction["score_y"]) == (4., 6.)
print("Python / bundle / CLI smoke passed")
PY
```

**Python：读取已有 hidden**

```python
import numpy as np
from prism_readout import load_bundle

# 新 clone 使用从已有机器复制来的 bundle；1D 改为对应的 1d 目录。
reader = load_bundle("/path/to/copied/models/2d")
hidden = np.load("block35_hidden.npy", mmap_mode="r", allow_pickle=False)

# 必须保留这条场景原始 objects 名单的顺序，不能自行按字母排序。
a, b = reader.object_slots(["Dot", "Van", "Ace"], [("Dot", "Van"), ("Ace", "Dot")])
result = reader.read_hidden(hidden, answer_positions=[100, 200], a_slots=a, b_slots=b)
print(result.labels)       # [N]，例如 ['NE', 'SW']
print(result.scores)       # [N,2]；1D 为 [N,1]
print(result.slot_scores)  # [N,2,12]；1D 为 [N,1,12]
```

`answer_positions` 是原完整 token 序列中答案首 token 的零基位置 p，实际窗口严格为 `[p-4,p)`。不包含当前答案，不允许自动补短窗。若输入只有答案前缀，p 可以恰好等于序列长度。若缓存只保存从绝对位置 k 开始的状态，传 `hidden_offset=k`；答案位置仍使用完整序列坐标。

已有窗口或均值时可直接调用，所有接口都保留 batch 轴：

```python
result = reader.read_windows(windows, a_slots=a, b_slots=b)  # [N,4,5120]
result = reader.read_means(means, a_slots=a, b_slots=b)      # [N,5120]
```

浮点 hidden 和原始 `uint16` BF16 位缓存均可输入；`uint16` 会按 BF16 位模式解码，不当作整数数值。运算顺序与原实验一致：转 float64 → 窗口均值 → `@ U` → `@ W` → 槽位差，无中心化、归一化或截距。1D 与 2D 的 U 不可混用。直接传槽号时，调用方负责保证槽号属于当前场景的实际名单；`object_slots` 可同时检查名字和名单长度。

**导出可移植模型文件**

以下命令在拥有历史源权重的机器执行。`--root` 指向保留这些产物的 PRISM 根目录，`--output` 必须是尚不存在的新目录。

```bash
python -m prism_readout export --dimension 1 --root /path/to/PRISM --output /path/to/models/1d
python -m prism_readout export --dimension 2 --root /path/to/PRISM --output /path/to/models/2d
```

每个目录包含 `basis.npy`、`weights.npy`、`metadata.json`，约 20 MiB。导出的是实际矩阵副本，无指向原实验目录的符号链接；元信息保留层号、窗口、模型 ID、源文件与数组校验信息。导出拒绝覆盖已有目录。

已有导出位于 `outputs/readout_models_20261105/1d/` 和 `outputs/readout_models_20261105/2d/`，未随 Git 分发。复制后，加载时只读取 bundle 内文件，不要求原机器目录存在。

```python
from prism_readout import export_bundle, load_bundle

export_bundle(reader, "/path/to/new_bundle")
reader = load_bundle("/path/to/new_bundle")
```

在保留历史源产物的机器，也可以直接调用 `load_pretrained(1, root="/path/to/PRISM")` 或 `load_pretrained(2, root=...)`；需先从 `prism_readout` 导入该函数。加载 bundle 后无需原仓库的 `outputs/`，但仍需通过上述轻量方式从源码导入，或安装 `prism_readout` 包。提取新 hidden 还需要原骨干模型；bundle 只包含读出参数，不包含 27B 骨干。

**命令行：缓存 → 预测 JSON**

`queries.json` 是按输出顺序排列的 JSON 数组：

```json
[
  {"query_id": "q000", "answer_position": 100, "a_slot": 0, "b_slot": 1},
  {"query_id": "q001", "answer_position": 200, "a_slot": 2, "b_slot": 0}
]
```

```bash
python -m prism_readout predict \
  --bundle /path/to/models/2d \
  --hidden block35_hidden.npy --input-kind sequence \
  --queries queries.json --output predictions.json
```

`--input-kind windows` 对应 `[N,4,5120]`，`means` 对应 `[N,5120]`；这两种输入的 queries 不需要 `answer_position`。`sequence` 可加 `--hidden-offset k`。仅在有历史源产物的机器可用 `--dimension 1 --root /path/to/PRISM` 代替 `--bundle`。CLI 不自动猜测答案 token 位置，输出文件已存在时拒绝覆盖。

输出是与 queries 同序的 JSON 数组，每项含 `a_slot`、`b_slot`、`score_x`、`prediction`；2D 另含 `score_y`，输入中的 `query_id` 原样保留，sequence 输入还保留 `answer_position`。

**从骨干提取新窗口**

```python
from jlens.qwen_text import QwenTextLensModel
from prism_readout import load_bundle, read_from_model

reader = load_bundle("/path/to/models/1d")
model = QwenTextLensModel.from_pretrained(
    "/path/to/Qwen3.8-27B", device="cuda:0", dtype="bfloat16", check=False
)
result = read_from_model(
    reader, model, input_ids=recorded_token_ids,
    answer_positions=[answer_position], a_slots=[0], b_slots=[1],
)
```

该接口使用模型的 block 输出，要求骨干已冻结且处于 eval 模式；沿用原实验逐层 detach、启用 activation gradient 的前向路径，在目标层捕获后早停，不反向传播，不改变参数或已有 hook。不要包在 `torch.inference_mode()` 内。单独提取窗口可用 `capture_windows(model, input_ids, answer_positions, layer=35, window_size=4)`。

重放原实验时应使用原始完整 token IDs、对应 checkpoint 和上文记录的测量环境，不重新 tokenize 已保存的生成文本。CPU 回归只验证已缓存状态到分数的计算；新环境的 GPU hidden 是否与旧测量一致，仍需真实校准。

代码入口：[reader.py](reader.py) 负责窗口/投影/预测，[artifacts.py](artifacts.py) 负责历史参数与 bundle，[capture.py](capture.py) 负责可选模型前向，[cli.py](cli.py) 负责命令行。原机器另有历史设置文件 `reports/RELATION_READOUT_1D_2D_EXPERIMENT_SETTINGS_20260926.zh-CN.md`，未包含在本次代码包提交中。

**运行测试**

轻量环境只需额外安装 pytest，即可运行读出、bundle 和 CLI 测试：

```bash
python -m pip install 'pytest>=8'
python -m pytest tests/test_relation_readout.py tests/test_readout_artifacts.py -q
```

完整环境还可运行依赖 Torch 的 CPU 模型捕获测试，不需要 GPU 或 27B 权重：

```bash
python -m pytest tests/test_relation_readout.py tests/test_readout_artifacts.py tests/test_readout_capture.py -q
```

两项真实缓存回归测试依赖原机器的历史 `outputs/`；新 clone 缺少这些文件时会明确 skip，其余合成测试仍可执行。不能把新 clone 的跳过记录当作完整真实缓存回归通过。

**常见错误**

| 现象 | 处理 |
|---|---|
| `No module named prism_readout` | 轻量路径须从仓库根目录运行；或在当前解释器对应环境中安装完整项目。 |
| `Pretrained artifact not found` | 新 clone 改用已复制 bundle 的 `load_bundle` / `--bundle`；`--root` 不能代替缺失的源权重。 |
| `metadata.json` 不存在或 `checksum mismatch` | 确认传入单个 `1d/` 或 `2d/` 目录，重新完整复制该目录内三个文件，不混用两套模型。 |
| hidden 形状错误或短窗口 | 检查输入类型、5120 维 hidden、W4 和绝对答案位置；裁剪缓存时提供正确的 `hidden_offset`，不要补零窗口。 |
| 槽位越界、未知名字、A/B 相同 | 使用当前场景原始名单顺序；槽号从 0 开始，A 与 B 必须不同。 |
| 输出文件或导出目录已存在 | 选择新的输出路径；工具不自动覆盖。 |
| 捕获提示 `eval mode`、`frozen` 或 `inference_mode` | 使用冻结、eval 状态的骨干，清理已有参数梯度，并在 `torch.inference_mode()` 外调用。 |

**本次整理的验证**

86 项专项 CPU 测试通过，包含真实缓存抽查、BF16、窗口坐标、槽位方向、模型捕获与 bundle/CLI。另对全部旧测试样本做数值回归：1D 3104 个关系的分数最大差为 0，2D 3054 个关系的分数最大差为 `7.11e-14`，两者预测均与原结果完全一致；正确数仍为 2590/3104 和 2598/3054。本次未运行真实 27B GPU 前向，也未修改封存的旧实验代码或权重。

记录：[专项测试日志](../reports/validation_readout_20261105/pytest.txt)、[完整数值回归](../reports/validation_readout_20261105/regression.json)。

2026-11-06 在以远端 `main` 为基线的独立工作目录运行完整测试：**110 passed、2 skipped**；两项跳过均依赖未分发的历史缓存。离线 wheel 构建、隔离虚拟环境安装、已安装包的 NumPy 读出及 `prism-readout` 命令入口检查通过；可选 Qwen 适配器可导入，未加载骨干或执行 GPU 前向。记录：[干净目录测试](../reports/validation_readout_20261106/clean_checkout_pytest.txt)、[安装检查](../reports/validation_readout_20261106/package_smoke.json)。
