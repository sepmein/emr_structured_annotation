# 原始试标结果描述性分析与两页PPT

统计实现：[descriptive_summary.py](../../emr_annotation/annotation_analysis/descriptive_summary.py)。
可编辑PPT实现：[descriptive_presentation.mjs](../../emr_annotation/annotation_analysis/templates/descriptive_presentation.mjs)。

输入使用用户指定的12份2026-10-10导出，当前目录为
`data/trial_annotation_exports_20261010_v001/`；旧`batch_test_flight_20261010`为隐藏Junction。
复用`trial_batch.integrate`按项目和任务键整合，仅提交内容相同才去重。
出现提交冲突、缺少明确双标配对时停止，不选择最新答案。

```powershell
python -m emr_annotation.annotation_analysis.descriptive_summary --input-dir data/trial_annotation_exports_20261010_v001 --output-dir output/trial_annotation_exports_20261010_v001/annotation_analysis/<new_run_id>
```

每次运行使用新run_id。分析输出包含聚合JSON、实体分类/标签/属性字段/取值CSV、显示用XML快照及来源和代码manifest。
不复制病历原文；来源清单用于内部追溯。

PPT两页共6个原生可编辑图表。第一页展示病历条数、标注人次、实体标注次数、属性填写次数、实体分类和高频标签；病例判断及关系总量用文字说明。
第二页展示9项属性填写次数、存在状态/时间属性/检验结果的取值比例，并说明标本和检测方式的主要分布。
不展示逐账号次数，也不制作全量关系类型分布图。

PPT作者脚本需要Codex提供的`@oai/artifact-tool`、Node、Python及演示文稿finalizer。
将作者脚本复制到新运行的`delivery/<new_run_id>/build/`，只在该build中将`node_modules`联接到已配置runtime包目录。
设置`RUNTIME_NODE_MODULES`，传入`--summary`、`--workspace`、`--skill-dir`、`--runtime-python`后运行。
PPT保存到`final/`，校验回执、预览和修订草稿保留在`build/`。
本轮位置：`output/trial_annotation_exports_20261010_v001/{annotation_analysis,delivery}/run_20261012_130849_descriptive/`。

## 统计与验证边界

- 一次标注人次为账号在一条任务上保存的一份未取消标注，不是点击、修改事件或已核实人员数。
- 原始双标分别计数，不裁决、不合并实体；每个保存的实体标签实例计一次。
- 属性填写次数按非病例级Choices记录计；取值比例仅以该字段已填写的值为分母。
- 属性空白、不适用和“原文未说明”不合并。未核实历史项目配置，因此不宣称填值完整率或医学正确率。
- XML仅提供实体类别及选项别名的显示名称，保存当前快照，不宣称这是标注时项目XML。
- 病历按任务数计，不宣称患者数、临床发生率、模型效果或裁决后质量。
- 第10位高频标签存在并列时全部展示，本批共11个高频标签。

验证：运行`python -m unittest discover -s tests -p test_descriptive_summary.py -v`，并复算源文件去重后的加总和PPT图表缓存数据。
PPT另检查原生图表及嵌入工作簿、两页总数、字体和布局，并逐页渲染检查。
这些检查不等于在PowerPoint应用中打开、编辑、保存的验收，也不替代医学复核。
