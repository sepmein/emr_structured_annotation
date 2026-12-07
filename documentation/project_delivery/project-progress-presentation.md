# 项目阶段汇报 PPT 维护入口

汇报脚本为 [project_progress_presentation.mjs](../../emr_annotation/evaluation/project_progress_presentation.mjs)。
脚本读取已复核的汇总快照、人工冻结清单、流程核查回执及检测属性审计，不读取或展示真实病历正文。
Schema 检测记录示例是虚构示意。具体结果、PPT、输入哈希和验证回执均留在对应 output 运行，不放入源码。

## 文件与内容

运行位置采用 `output/<batch_id>/delivery/<run_id>/`；本轮入口是
`output/schema_training_trial_20261011_v001/delivery/run_presentation_001/`。

- `final/`：可交付的 PPTX。
- `storyline.json`：页面逻辑及每页证据来源。
- `presentation_manifest.json`：输入、脚本和 PPTX 哈希，以及实际验证状态。
- `assets/`：封面概念插画与来源、生成提示词。
- `.codex_build/`：私有构建副本、候选文件、最终文件渲染及验证回执，不作为用户交付材料。

采用 16:9、微软雅黑、可编辑文字和原生图表，突出统一规范、人工控制、证据留存和实测结果。
最后两页分别说明不足和下一步。目标尚未实现时必须保持阶段汇报定位，不将最高测试分数改写为验证选中模型的结果。
病例准确率、病例 macro F1、实体严格匹配 F1及属性已知槽位正确比例分开描述。

## 重建方式

使用本地 bundled Node 与 `@oai/artifact-tool`，将脚本复制至该运行的私有构建目录，使其能够解析运行时依赖。
设置 `RUNTIME_NODE_MODULES` 指向已安装的 bundled Node modules。脚本参数如下：

```text
--snapshot <reviewed_snapshot.json>
--freeze <freeze_manifest.json>
--verification <pipeline_verification.json>
--attributes <pathogen_attributes.json>
--workspace <新的绝对运行目录>
--cover <封面概念插画.png>
--skill-dir <presentations 技能绝对目录>
--runtime-python <bundled Python 路径>
--output-name <新的 PPTX 文件名，可省略>
```

已有最终文件不覆盖。修改后使用新的 run_id 或文件名，保留旧版本。
脚本调用技能 finalizer，核查包结构、页面几何、字体声明、原生图表及内嵌数据，然后重新导入最终 PPTX 渲染每一页。
图表单元格为兼容 Excel 保留 15 位有效数字，输入快照及其哈希保持原样。

导出后还需逐页查看最终文件的渲染、核对图表数据与来源，并将实际检查写入运行清单。
结构检查及 Artifact Tool 渲染通过不等同于在原生 PowerPoint 中打开验收，不得将未执行的检查写为完成。

## 2026-10-12 按最新结果更新

当前更新版运行：`output/schema_training_trial_20261011_v001/delivery/run_presentation_002/`，实际文件位于D盘同批次delivery目录，E盘保留本地Junction。原`run_presentation_001`不覆盖。

更新入口为 [update_project_progress_presentation.mjs](../../emr_annotation/evaluation/update_project_progress_presentation.mjs)。直接导入旧11页PPTX，保留封面资产、字体、布局、可编辑表格和图表；第2—6页保持，封面及第7—11页按`delivery/run_error_driven_002`的已复核汇总更新。

新增参数：`--source`旧PPTX、`--snapshot`最新汇总、`--verification`重载/冻结核查、`--before-summary`和`--after-summary`前后诊断；另沿用`--workspace`、`--skill-dir`、`--runtime-python`、`--output-name`，并提供`--source-tree`记录代码版本。运行时必须设置`RUNTIME_NODE_MODULES`，私有构建目录使用bundled依赖的node_modules联接。

导入/导出会丢失旧图表内嵌Excel文件，包修复由 [restore_presentation_workbooks.py](../../emr_annotation/evaluation/restore_presentation_workbooks.py)恢复已验证的原工作簿：未改图表的工作簿保持字节一致，只对完整字面量快照更新受影响单元格和范围。检测到源单元格公式或无法支持的结构会停止，不编造公式来源。最终仍通过技能原包结构、字体、图表范围与工作簿数据校验，再导入最终文件逐页渲染。

本次实体严格F1为82.55%、阳性已知槽位正确7/7（3位患者）；病例四分类保留59.00%，新试验最高65.42%未获验证选中。不同指标及开发批次边界分别说明，最后两页保留少数属性局限和下一步独立验收计划。具体文件、实际哈希、逐页检查与原生PowerPoint未执行的边界见新运行清单。

## 国家疾控局来访25页整合版

新入口为[visit_report_presentation.mjs](../../emr_annotation/evaluation/visit_report_presentation.mjs)，页面结构见[25页讲述提纲](国家疾控局来访汇报_讲述提纲_v0.1.md)。采用负责人指定国家版背景和七区团队汇总，只展示汇总信息、可编辑图表及虚构数据的实际工具截图，不放入名单电话或真实病历正文。

新运行位于`output/visit_report_materials_20261012_v001/delivery/<run_id>/`。`input_bundle.json`记录复核汇总、源文件路径及哈希；封面之后安排背景、模型架构及训练开发、指南标签、团队培训质控四页。总25页，前21页主讲，后4页完整49类附表，计划约18分钟。指定大模型对照及医院容量仍待实测，不填写虚构结果。

新增[标注记录耗时与完整模型速度](../model_evaluation/annotation-time-model-speed.md)汇总。人工相关每例只用两人平均记录耗时；单次lead_time分布另按标注统计，极端值保留。模型统计按全部原文、预热后单例串行复测，计时范围与硬件显示在讲稿和结果页。

重建参数为`--bundle`汇总包、`--workspace`新运行目录、`--skill-dir`技能目录、`--runtime-python`bundled Python，以及可选`--output-name`。原生表格、柱图、散点与架构对象均可编辑。finalizer为新字面量图表生成对应工作簿并核对数据，不复用不相符的旧工作簿。最终PPTX需重新导入并逐页检查，再记录实际完成状态；仅布局草稿或测速待测页不能作为正式交付。

本轮正式整合版为[25页PPTX](../../output/visit_report_materials_20261012_v001/delivery/run_004/final/国家疾控局来访汇报_整合版25页_20261014.pptx)，清单见[presentation_manifest.json](../../output/visit_report_materials_20261012_v001/delivery/run_004/presentation_manifest.json)。已纳入刚完成的384/8192配对试验，分别说明验证选择与开发结果，保留已保存组合模型。标注与模型速度的[独立分析图和分长度表](../../output/visit_report_materials_20261012_v001/annotation_analysis/run_timing_report_001/report.md)已有实际结果。

25页均从最终文件渲染检查；修复附表内边距后，布局检查无溢出警告，全部49类与源表核对一致。包结构、字体声明、原生图表及工作簿核查通过；未执行原生PowerPoint打开验收和正式讲述排练。前期草稿运行保留，不覆盖。

## 前部信息密度与专业内容增强

负责人要求增加工作展示，修订为[架构与质控增强版](../../output/visit_report_materials_20261012_v001/delivery/run_006/final/国家疾控局来访汇报_25页_架构与质控增强版_20261014.pptx)，总页数仍为25页。第2—5、7—10页重新组织为任务矩阵、内部架构、标签内容图、团队单位表、转换合同、工具能力矩阵和双人分支流程；其余页面的原指标与证据保留。

模型图依据当前网络、融合实现及选中配置展开，显示低秩跨度打分、256维实体表示、9属性与5关系任务头、跨窗及原文校正，以及专用抽取器的772/473维特征、双路192维投影和门控病例融合。最新实体纠错仍未接入病例特征，不画成共享端到端网络。

团队图采用负责人名单的单位层级汇总，列区疾控、医院及社区卫生服务中心、代表单位和各区人数，个人信息不入PPT。双标流程呈现同例两份标注、导出审计、实际标注人配对、四层差异、全文查漏与人员核查、参考冻结；明确自研的是围绕Label Studio的配套工具，不声称实现自动盲法、自动医学裁决或自动回写。

来源、可编辑对象和修订验证见新运行清单。主讲建议约19分20秒，属于排练预算，仍需正式计时。

## 单页模型架构图

单页更新入口为 [update_model_architecture_presentation.mjs](../../emr_annotation/evaluation/update_model_architecture_presentation.mjs)。导入2026-10-10的两页来源PPT，保留第1页尺寸、主题、标题对象及蓝绿橙配色，更新为单页可编辑架构图。原PPT及其旧训练原理页保持原件，新文件不携带已过时的训练页。

当前交付为 [mmBERT单页架构图](../../output/model_architecture_20261012_v001/delivery/run_002/final/mmBERT模型架构图_20261012.pptx)，预览、输入哈希、代码状态、参数和实际检查见同目录运行清单。`run_001`保留首次排版，`run_002`修复公式与连接线交叉及底部分支文字换行。

图依据已选组合配置和当前实现展示384 token、96重叠窗口，49类跨度抽取、256维实体表示、字符边界修正、9属性头、5关系加无关系的候选头，以及局部候选补全和原文检测状态绑定。病例分支使用自身抽取器，772维文本和473维结构证据分别投影192维，门控及分支概率融合后输出分层四分类和辅助线索。最新实体纠错未接入病例特征；已完成的8192窗口试验没有替换当前选用组件。

复现时将维护脚本复制到新运行的`.build/`，该目录的`node_modules`联接到bundled运行时。参数为`--source`原PPT、`--selected-config`组合配置、`--workspace`新运行目录、`--source-tree`仓库根、`--skill-dir`演示文稿技能及`--runtime-python`bundled Python；设置`RUNTIME_NODE`与`RUNTIME_NODE_MODULES`。脚本只读取实现和配置，不读取病例数据、不加载模型权重。实际运行先遵循演示文稿技能的authoring marker流程。

本轮已对最终PPT重新导入、渲染并查看单页，包结构、字体、页面几何检查通过，修订后无连接线覆盖文字警告；未执行原生PowerPoint打开验收。本轮只更新模型图，没有训练模型或替换Label Studio服务。

## 架构与训练原理两页版

[两页合并版](../../output/model_architecture_20261012_v001/delivery/run_003/final/mmBERT模型架构与训练原理_20261012.pptx)保留最新架构页，新增按当前选中组件更新的训练原理页。维护入口为[update_model_training_presentation.mjs](../../emr_annotation/evaluation/update_model_training_presentation.mjs)，在上一节参数基础上增加`--architecture`引用最新单页PPT。读取已选实体与病例组件的真实训练回执，区分后12层实体微调、独立病例抽取器冻结后的融合训练以及验证选模，不继续使用旧LoRA说明。

两页备注均改为可直接讲述的中文说明，按图的顺序解释token、跨度、损失、门控和选模，保留训练特征非折外、关系参考不完整及开发测试边界。最终两页重新导入、渲染并查看，包结构、字体与几何检查通过且无布局警告；本次未加载模型、重训或执行原生PowerPoint验收。单页版及旧两页原件保留。
