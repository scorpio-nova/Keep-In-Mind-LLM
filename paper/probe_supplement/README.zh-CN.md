# 1D / 2D 实验设置与跨问题统计下载包

日期：2026-09-26。

本目录基于原始下载包整理，仅对材料中的机器专用路径作匿名化处理，改为项目相对路径或通用环境说明；实验数据与统计数值未改动。`MANIFEST.sha256` 已按当前 21 个文件重新生成，不再表示原下载包的逐字节校验值。

建议先打开 `reports/RELATION_READOUT_1D_2D_EXPERIMENT_SETTINGS_20260926.zh-CN.md`。它包含数据来源、完整轨迹划分、模型与梯度子空间、训练超参数、测试准确率，以及新增的跨问题保持率汇总。

`reports/RELATION_READOUT_CROSS_QUESTION_20260926.zh-CN.md` 提供完整跨问题定义、d=0–65 结果、分轴指标、replay 分组与曲线。

## 统计口径

每个对象对问题算一题。固定第 i 题的对象对与原 JSON 答案，在第 i+d 题的答案前 W4 窗口重读该对象对。d 不是模型调用轮数；当前统计同时包含同一次 JSON 内部的跨问题比较和跨调用比较。

## 可直接打开的结果

- `outputs/relation_cross_question_20260926/lag_0_to_5_by_axis.csv`：d=0–5 的两维、replay 分组、2D 分轴、micro 与 unit-macro。
- `outputs/relation_cross_question_20260926/lag_metrics.csv`：完整 d=0–65 统计。
- `outputs/relation_cross_question_20260926/comparisons.csv.gz`：127590 条逐项比较（含 d=0 基准），解压为 CSV 后可核对源题、目标题和分数。
- 同目录的 PNG / PDF：micro、unit-macro 曲线。
- `MANIFEST.sha256`：包内文件校验值。

报告内图表使用相对路径，解压后保留目录结构即可查看。原始模型权重与 hidden 缓存不在包内；相关原始来源链接及脚本的全量重算需要完整项目环境。
