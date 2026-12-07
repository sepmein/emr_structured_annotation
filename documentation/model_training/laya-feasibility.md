# Laya 技术路径：当前调研与试验入口

2026-10-18 对用户指定的 [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) 完成公开源码及本项目现状核查。固定版本 `d74e8be46ef5241e4ba2b16cd25e896f24f71373`，完整[调研报告](../../output/model_route_research_20261018_v001/research/run_001/report.md)与[来源清单](../../output/model_route_research_20261018_v001/research/run_001/research_manifest.json)保存于 research 运行目录。

当前判断：保留 mmBERT 实体抽取器，优先对照实体条件、字段与候选文本参与的属性判别；其次考虑完整检测记录支持的病例判断和校准后的复核分流。公开 Laya 检查点作为对照，不能直接承诺替代实体跨度模型或改善临床效果。

## 必须带入后续试验的已有结果

- [10 月 11 日架构分析](laya-architecture-analysis.md)为历史快照。其中“实体条件查询头尚未实现”已被后续实验更新。
- `modeling/attribute_context.py` 已实现实体条件局部注意力。`training/run_attribute_context_001` 实际训练 20 轮，验证选回 epoch 0；不能重复宣称“加查询头”已有增益。
- 当前[错误驱动改进](error-driven-improvement.md)包含原文检测证据绑定约束。新方法应与“原头＋已选约束”比较。
- [8K 长窗口试验](mmbert-long-context.md)已执行训练与重载；原生长窗口不是此次引入 Laya 的新能力。

后续先固定实体候选，分别比较公开 Laya 零样本、受监督适配和本地候选语义判别设计。逐值支持、阳性召回、错绑、联合记录匹配与端到端成本分开报告；保持患者分组，已用开发集不能作为独立验收。完整对照矩阵、停止条件及工程边界见报告。

本次仅调研，未安装 Laya、下载模型检查点或开始训练。研究来源和汇总不包含病例原文；原环境、权重、Schema 和线上服务保持既有状态。
