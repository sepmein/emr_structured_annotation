# 人工复核结果与主要修正两页PPT

统计入口：[review_descriptive_summary.py](../../emr_annotation/annotation_analysis/review_descriptive_summary.py)。
可编辑演示文稿入口：[review_descriptive_presentation.mjs](../../emr_annotation/annotation_analysis/templates/review_descriptive_presentation.mjs)。

本轮使用`schema_training_trial_20261011_v001`批次：原始双标及裁决草稿来自`adjudication/run_review_tool_002`，人工参考来自`adjudication/run_human_freeze_001`。参考含182例，冻结清单记录`expert_signed=false`；PPT采用人工复核结果定位，不将其改写为独立专家签署金标。

## 页面内容

1. 复核范围、完成情况、最终参考规模、原双标分歧及一致病例的最终分类变化，并以原生横向条形图展示四类最终病例判断。
2. 人工修改覆盖范围、属性和实体修改、原双标未覆盖提及、主要修正涉及病历数，以及一个最小证据词组的可追溯案例。仅显示必要词组，不复制完整病历或患者标识。图表和案例表格均可编辑。

## 统计口径

- 人工修改按核查点`modified`状态计算，比较对象为既有AI裁决草稿。原实体变化可能连带多个属性、关系点，因此修改点不等于独立错误或医学问题数。
- `choices`按`from_name`区分病例判断和实体属性；原实体与新增实体点归入实体，原关系与最终关系点归入关系。修改点类别互斥，但涉及病例在类别间可以交叉。
- 原双标病例变化比较两份原判与最终冻结参考。双方原判一致但最终改变的病例另列，不能仅查分歧项。
- 双方未覆盖实体是最终参考中与两份原始标注均无跨度重叠的提及，包含AI草稿补充，不归因为全部人工新增。
- 病例分类“待专业复核”“信息不足”与工作流未确认状态不同。确认完成不表示临床问题均已解决。关系仅为已标正例，不评价完整关系准确率。
- 案例的规则及理由可能沿用草稿；没有独立书面专家说明时，不表述为独立专家医学意见。

## 重建与保存

先只读核对冻结文件SHA256，再按病例读取原始双标和点记录，与既有统计复算核对。新输出目录必须不存在；不修改审查数据库、原始导出和冻结文件。

```powershell
python -m emr_annotation.annotation_analysis.review_descriptive_summary `
  --review-dir output/<batch_id>/adjudication/<review_run> `
  --freeze-dir output/<batch_id>/adjudication/<freeze_run> `
  --statistics-path output/<batch_id>/annotation_analysis/<statistics_run>/statistics.json `
  --output-dir output/<batch_id>/annotation_analysis/<new_run_id>
```

输出`summary.json`和`modification_ledger.json`，记录输入哈希、代码哈希、Git版本、未提交状态、统计定义及实际核对结果。案例词组及原文偏移只保留在output统计和PPT内部追溯记录中。

PPT使用bundled Node和`@oai/artifact-tool`。将维护脚本复制到新delivery运行的`build/`，将其中`node_modules`联接至bundled依赖，设置`RUNTIME_NODE_MODULES`，并按演示文稿技能运行一次authoring marker。参数为：

```text
--summary <summary.json绝对路径>
--workspace <新的delivery运行绝对目录>
--skill-dir <Presentations技能绝对目录>
--runtime-python <bundled Python绝对路径>
--source-tree <仓库绝对目录>
--output-name <可选的新PPTX文件名>
```

本轮分析：`output/schema_training_trial_20261011_v001/annotation_analysis/run_review_descriptive_20261012_001/`。

本轮交付：[两页PPTX](../../output/schema_training_trial_20261011_v001/delivery/run_review_descriptive_20261012_001/final/复核结果与主要修正_两页.pptx)。来源、代码状态、参数、结果哈希与实际检查记录位于同运行`manifest.json`；构建文件、逐页渲染、布局及验证回执位于`build/`。

验证包括冻结哈希、病例配对、核查点总计、原判一致病例数、双方未覆盖提及数的复算；最终PPT包结构、字体声明、两张原生图表及数据工作簿、原生表格、页面几何检查，以及从最终文件重新导入的两页渲染检查。未执行原生PowerPoint打开、编辑和保存验收，也不构成独立专家医学验收。
