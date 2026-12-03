# 实验结果

本目录提供课程实验的汇总指标与统计图。

- [验证集指标](validation_metrics.csv)：Macro-F1、冲突识别率、过度判断率、一致样本校准率和加权总分。
- [Kaggle Public](public_scores.csv)：实际提交反馈的加权总分。
- [验证指标图](validation_metrics.png)、[Public 分数图](public_scores.png)、[推理方式对照](inference_ablation.png)。

加权总分为 `0.5 × Macro-F1 + 0.3 × 冲突识别率 + 0.2 × 一致样本校准率`，过度判断率为 `1 − 冲突识别率`。

原始基线包含中性预测，后期整体情绪采用正负二分类；本地 Macro-F1 按真值和预测标签的并集计算。SFT 和 GRPO 使用独立模态规则；对照 SFT、蒸馏 SFT、视觉增强的组合验证结果采用按视频分组的五折折外门限。多模型方案使用视觉增强模型的整体情绪和 VT 决策，以及音频专项模型的 VA 直接判断。

固定版本的推理门限及权重校验值位于 `../artifacts/inference/`。新训练权重应重新评估并生成对应的门限配置。
