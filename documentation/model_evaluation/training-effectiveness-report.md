# 系统性模型训练成效报告

本报告整合版本演进、固定参考对照、实体分项、属性与关系、病例分类、错误分析、推理速度及后续验收。维护生成器在[evaluation业务包](../../emr_annotation/evaluation/training_effectiveness_report.py)，图表模板为[training_effectiveness_report.jsx](../../emr_annotation/evaluation/templates/training_effectiveness_report.jsx)。不修改人工参考，不加载模型或发送请求；读取既有预测重新评分。

## 生成与证据范围

```powershell
python -m emr_annotation.evaluation.training_effectiveness_report `
  --batch-dir output/schema_training_trial_20261011_v001 `
  --timing-dir output/visit_report_materials_20261012_v001/annotation_analysis/run_timing_002 `
  --speed-dir output/visit_report_materials_20261012_v001/evaluation/run_model_speed_002 `
  --output-dir output/schema_training_trial_20261011_v001/delivery/<新run_id>
```

生成器拒绝覆盖既有运行目录。当前整合读取的是明确登记的历史分支，不能自动声称覆盖将来的新实验。`report.md`提供正文及完整实体附表；`reviewed_snapshot.json`仅含汇总、匿名测速点和来源；`calculation_checks.json`记录复算、患者/精确全文边界、冻结哈希及患者组bootstrap；`report_manifest.json`保存精确输入路径、SHA256、代码版本及未提交状态。

交互网页采用已安装Data报告运行时：用reviewed_snapshot准备新的report_app，读取其AGENTS.md，将维护模板放入src/content/report/ReportContent.jsx，使用官方构建入口。生成网页、截图和检查回执均在同一output运行中；可移植单文件HTML使用运行时export-offline入口，不重新实现图表。

本轮成品为`output/schema_training_trial_20261011_v001/delivery/run_training_effectiveness_001/`。网页数据保留49类及空值；支持实体范围切换、混淆矩阵数量/行归一切换、逐类/属性搜索和来源查看。[本地页面验证器](../../emr_annotation/evaluation/verify_training_effectiveness_report.cjs)仅检查本机已编译页面和汇总数据。

## 解释边界

- 原始双标、AI样例和人工确认参考分别登记；不同参考下的分数不相连。
- 当前固定开发集参与过诊断，不能称独立验收。患者组重采样描述该批波动，不消除开发复用偏倚；独立专家、多种子及近重复检查仍需单独完成。
- 组合方案含学习候选及确定性约束，其收益不全归为神经网络训练。
- 属性只评价合法已知槽位，关系只报告已知正例召回；完整记录匹配和完整关系P/F1不能由现有指标推算。
- 人工lead_time与模型推理计时范围不同，不计算节时或替代倍率；HTTP容量和实际多人接入另行验收。
- 网页不嵌入真实病例原文、患者/标注者标识。私有清单中的运行路径仅用于本地复现，公开分享需另行选择交付范围。

沿用[逐项错误改进说明](../model_training/error-driven-improvement.md)、[长窗口配对试验](../model_training/mmbert-long-context.md)及[标注记录耗时和当前模型速度](annotation-time-model-speed.md)的当前口径。
