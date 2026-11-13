**二维关系探针：固定 rank 512，答案前窗口与正则强度调参**

验证集选择的梯度子空间配置为 W4、λ=0.0001。其测试集 joint micro 为 85.07%，unit-macro 为 86.82%；相对原 W4、λ=0.001 梯度子空间结果分别变化 +4.72 和 +2.51 个百分点。

本轮固定沿用原实验中仅由 train 梯度构建的 rank-512 子空间。梯度子空间与完整 5120 维原空间采用相同探针结构，各搜索 W∈{1,2,4} × λ∈{0.0001,0.0003,0.001,0.003,0.01}，各 15 个候选，共 30 个。Wk 表示答案 token 之前最后 k 个位置 [answer_position−k, answer_position) 的隐状态均值；BF16 按原始位模式解码后，以 float64 求均值。

全部候选在 train 上拟合，统一以 validation 的 unit-macro joint accuracy 最大值选模。三个角色分别为：梯度子空间全 15 项最优；原空间全 15 项最优；固定为梯度最优窗口后，在原空间该窗口的 5 个 λ 中选择最优。三个角色全部确定后，才计算它们的 test 指标。若角色选中同一模型，应视为同一模型的两种比较角色。全候选 CSV 只包含 train/validation 指标。

其中 2 个 W4、λ=0.001 候选复用原实验已认证的模型权重，并重新核验 train/validation 指标；其余 28 个候选重新拟合。

选模记录：`{"lambda_tie_order": [0.001, 0.003, 0.01, 0.0003, 0.0001], "metric": "validation.overall.accuracy.unit_macro.joint", "selected_at": "2026-09-24T10:26:42.247928+00:00", "test_used_for_selection": false, "window_tie_order": [4, 2, 1]}`。

下表列出三个角色的配置与验证集分数。

| 角色 | 模型 | 窗口 | λ | 验证 joint micro | 验证 joint unit-macro |
| --- | --- | --- | --- | --- | --- |
| 梯度子空间最优 | gradient512__answer_pre_w4__lambda0.0001 | W4 | 0.0001 | 80.13% | 83.15% |
| 原空间全网格最优 | full__answer_pre_w4__lambda0.0001 | W4 | 0.0001 | 79.65% | 79.25% |
| 原空间同窗口对照 | full__answer_pre_w4__lambda0.0001 | W4 | 0.0001 | 79.65% | 79.25% |

划分按完整 unit 和完整 trajectory 保留，独立核验两者均不跨 train/validation/test。本轮保留原始全部 query 行及行顺序，没有按 query 随机重切分；同一 unit 下的不同 query order 与 replay 条件沿用原划分。

| split | query 数 | unit 数 | trajectory 数 | replay=0 query 数 | replay=1 query 数 |
| --- | --- | --- | --- | --- | --- |
| train | 6174 | 36 | 287 | 3054 | 3120 |
| validation | 3120 | 18 | 144 | 1560 | 1560 |
| test | 3054 | 18 | 143 | 1494 | 1560 |

特征覆盖 1994 个 capture、12348 个 query 行、574 条 trajectory。其中 18 个源 capture 本来就没有有效 query，其索引保留在特征 manifest；全部源 capture 均已核验。重算 W4 与原始 W4 数组逐元素完全一致，最大绝对误差为 0。

标签来自原模型当前回合实际生成 JSON 中的关系字段（NE/NW/SE/SW），不以外部几何真值替代。joint 要求水平和垂直方向同时正确。micro 按所有 query 汇总；trajectory-macro 先在每条轨迹内汇总；unit-macro 在 unit 内对轨迹准确率平均，再对 unit 等权平均，因此不会让 query 更多的大 unit 占据更大权重。

下表为所选角色的整体 test 结果；Δ 均相对各自空间原 W4、λ=0.001 基线，单位为百分点。

| 角色 | test 水平 micro | test 垂直 micro | test joint micro | Δ micro (pp) | test joint unit-macro | Δ unit-macro (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 梯度子空间最优 | 90.83% | 91.85% | 85.07% | +4.72 | 86.82% | +2.51 |
| 原空间全网格最优 | 90.34% | 91.65% | 84.48% | +2.06 | 86.18% | +1.89 |
| 原空间同窗口对照 | 90.34% | 91.65% | 84.48% | +2.06 | 86.18% | +1.89 |

以下分别列出 test 的 replay=0 与 replay=1，Δ 也在相同 replay 子集内与原基线比较；两种 replay 条件均参加既定 train/validation/test 流程，没有用某一 replay 子集另行选模。

| 角色 | replay | query 数 | joint micro | Δ micro (pp) | joint unit-macro | Δ unit-macro (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| 梯度子空间最优 | 0 | 1494 | 85.81% | +4.42 | 90.87% | +3.28 |
| 梯度子空间最优 | 1 | 1560 | 84.36% | +5.00 | 82.85% | +1.74 |
| 原空间全网格最优 | 0 | 1494 | 84.27% | +1.67 | 88.66% | +1.45 |
| 原空间全网格最优 | 1 | 1560 | 84.68% | +2.44 | 83.76% | +2.33 |
| 原空间同窗口对照 | 0 | 1494 | 84.27% | +1.67 | 88.66% | +1.45 |
| 原空间同窗口对照 | 1 | 1560 | 84.68% | +2.44 | 83.76% | +2.33 |

梯度最优相对原空间对照的 test 差值如下；正数表示梯度子空间准确率更高。同窗口角色控制窗口宽度，两个空间的 λ 均由各自验证分数确定。

| 对照角色 | 梯度−对照 joint micro (pp) | 梯度−对照 joint unit-macro (pp) |
| --- | --- | --- |
| 原空间全网格最优 | +0.59 | +0.65 |
| 原空间同窗口对照 | +0.59 | +0.65 |

这是当前 query 答案前表示对当前回合模型 JSON 标签的可解码性测试。没有在后续时间点重新测量同一个旧 query 的关系，因此这些分数不是历史关系保持率。本轮 test 不参与候选排序；但它与原 W4 实验使用相同 heldout split，此前已有原实验的 test 结果，不能将本轮称为一套全新、此前未查看过的测试集。

全部候选的 train/validation joint 指标如下；完整水平、垂直、trajectory-macro 与收敛诊断见 [all_candidates.csv](../outputs/relation_2d_tuning_20260924/all_candidates.csv)。

| 空间 | 窗口 | λ | train joint micro | train joint unit-macro | validation joint micro | validation joint unit-macro | 所选角色 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gradient512 | W1 | 0.0001 | 93.47% | 96.66% | 39.33% | 40.51% | — |
| gradient512 | W1 | 0.0003 | 85.71% | 91.96% | 39.10% | 41.00% | — |
| gradient512 | W1 | 0.001 | 76.76% | 85.65% | 38.01% | 40.95% | — |
| gradient512 | W1 | 0.003 | 67.30% | 77.57% | 36.67% | 40.27% | — |
| gradient512 | W1 | 0.01 | 58.03% | 68.50% | 34.81% | 39.26% | — |
| gradient512 | W2 | 0.0001 | 96.57% | 98.41% | 53.56% | 59.55% | — |
| gradient512 | W2 | 0.0003 | 90.77% | 94.93% | 53.69% | 59.33% | — |
| gradient512 | W2 | 0.001 | 82.91% | 89.17% | 51.96% | 58.61% | — |
| gradient512 | W2 | 0.003 | 76.11% | 82.91% | 50.35% | 54.17% | — |
| gradient512 | W2 | 0.01 | 67.96% | 75.60% | 47.72% | 51.57% | — |
| gradient512 | W4 | 0.0001 | 99.85% | 99.94% | 80.13% | 83.15% | 梯度子空间最优 |
| gradient512 | W4 | 0.0003 | 98.80% | 99.45% | 79.10% | 79.82% | — |
| gradient512 | W4 | 0.001 | 95.55% | 97.65% | 76.67% | 78.33% | — |
| gradient512 | W4 | 0.003 | 90.41% | 94.17% | 72.69% | 75.65% | — |
| gradient512 | W4 | 0.01 | 82.30% | 87.95% | 65.51% | 70.15% | — |
| full | W1 | 0.0001 | 100.00% | 100.00% | 41.79% | 44.40% | — |
| full | W1 | 0.0003 | 99.97% | 99.99% | 41.31% | 43.92% | — |
| full | W1 | 0.001 | 99.14% | 99.66% | 40.96% | 42.85% | — |
| full | W1 | 0.003 | 93.65% | 96.92% | 39.29% | 41.60% | — |
| full | W1 | 0.01 | 81.44% | 89.45% | 37.08% | 40.60% | — |
| full | W2 | 0.0001 | 100.00% | 100.00% | 55.19% | 61.14% | — |
| full | W2 | 0.0003 | 100.00% | 100.00% | 55.26% | 61.16% | — |
| full | W2 | 0.001 | 99.32% | 99.73% | 54.20% | 60.13% | — |
| full | W2 | 0.003 | 94.87% | 97.64% | 52.72% | 58.58% | — |
| full | W2 | 0.01 | 84.77% | 91.21% | 50.00% | 54.37% | — |
| full | W4 | 0.0001 | 100.00% | 100.00% | 79.65% | 79.25% | 原空间全网格最优、原空间同窗口对照 |
| full | W4 | 0.0003 | 100.00% | 100.00% | 78.94% | 78.67% | — |
| full | W4 | 0.001 | 99.87% | 99.95% | 77.53% | 77.80% | — |
| full | W4 | 0.003 | 98.06% | 99.17% | 74.36% | 75.89% | — |
| full | W4 | 0.01 | 92.65% | 96.42% | 69.68% | 72.56% | — |

收敛诊断覆盖 60 个轴向优化问题；60 个具有 convergence_certified=true。最大 objective-gap 上界为 6.98798e-09。

所选模型文件与完整 JSON 结果：

| 角色 | 模型权重 | 模型元数据 JSON |
| --- | --- | --- |
| 梯度子空间最优 | [gradient512__answer_pre_w4__lambda0.0001.npz](../outputs/relation_2d_tuning_20260924/models/gradient512__answer_pre_w4__lambda0.0001.npz) | [gradient512__answer_pre_w4__lambda0.0001.json](../outputs/relation_2d_tuning_20260924/candidates/gradient512__answer_pre_w4__lambda0.0001.json) |
| 原空间全网格最优 | [full__answer_pre_w4__lambda0.0001.npz](../outputs/relation_2d_tuning_20260924/models/full__answer_pre_w4__lambda0.0001.npz) | [full__answer_pre_w4__lambda0.0001.json](../outputs/relation_2d_tuning_20260924/candidates/full__answer_pre_w4__lambda0.0001.json) |
| 原空间同窗口对照 | [full__answer_pre_w4__lambda0.0001.npz](../outputs/relation_2d_tuning_20260924/models/full__answer_pre_w4__lambda0.0001.npz) | [full__answer_pre_w4__lambda0.0001.json](../outputs/relation_2d_tuning_20260924/candidates/full__answer_pre_w4__lambda0.0001.json) |

固定基底来源与原实验指纹见 [provenance.json](../outputs/relation_2d_tuning_20260924/provenance.json)；原始结构化结果见 [results.json](../outputs/relation_2d_tuning_20260924/results.json)，所选模型与 replay 分组的完整测试数值、原基线与百分点变化见 [selected_test_results.csv](../outputs/relation_2d_tuning_20260924/selected_test_results.csv)。CSV 准确率使用 0–1 小数，`delta_pp` 使用百分点。
