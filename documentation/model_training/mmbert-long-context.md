# mmBERT 384与8192 token配对重训

本入口沿用已冻结人工参考、患者划分及1000条合成训练数据，比较短窗口继续微调与原生长上下文适配。官方[mmBERT-base模型卡](https://huggingface.co/jhu-clsp/mmBERT-base)与本地配置均为8192最大序列长度；包括特殊token，不是8192汉字。保留全文，超过上限仍按96 token重叠分窗。

## 当前实现与复现

入口[train_long_context.py](../../modernbert_ml_backend/train_long_context.py)，实现[long_context_experiment.py](../../modernbert_ml_backend/training/long_context_experiment.py)，复用Schema跨度网络、训练、病例融合及评分模块。CLI帮助不导入模型库；真实执行使用已有独立GPU环境。

```powershell
& modernbert_ml_backend/.venv/Scripts/python.exe modernbert_ml_backend/train_long_context.py `
  --data-dir output/schema_training_trial_20261011_v001/training_data/run_hybrid_002 `
  --initial-checkpoint output/schema_training_trial_20261011_v001/training/run_refined_002 `
  --output-root D:/codex_outputs/emr_structured_annotation/schema_training_trial_20261011_v001 `
  --run-id <新的运行编号> --epochs 8 --batch-size 4
```

`--preflight-only`仅执行覆盖核查、跨度计算等价检查和完整8192 token实际反向传播。`--resume`复用同一运行已经完成、文件哈希一致的训练阶段，输入、训练预算和批量必须一致；失败/中断阶段应保留并换新run_id，不覆盖历史。

若只长窗组中断，可在尚未封存验证选择的同一套件中加`--resume --retry-long-run-id <新的阶段编号前缀>`：复用已核验短窗结果，长窗从相同初始权重重新训练，保留原中断目录及重试记录。

两组相同初始已训练权重、seed 42、任务头、后12层微调、学习率3e-6/1e-4、真实/合成权重5/0.1、难负例权重2、有效批量8、bf16和梯度检查点；各按真实验证选epoch与阈值。最大实体宽度仍48 token，字符边界修正和同类跨度抑制保留。

窗口数、监督重复次数、难负例池与每轮更新次数随窗口长度变化。这是实际流程的配对比较，不是所有计算预算严格相等的单因子机制证明，也不是从未训练任务头开始的两组预训练基座比较。

两组病例分类器使用同一分层融合结构和参数，分别从对应抽取器的预测生成训练证据，由验证选分支；训练特征尚非患者完整折外。额外保留原384权重的384推理、仅放宽至8192推理，区分推理设置变化与重训收益。组件选择先保存后读取开发测试参考。

## 计算、保存与报告

跨度头改为先计算有效起止配对的标量，再补齐尾部，避免保存大量补齐端点张量。已通过实际输出及梯度等价检查。编码器支持非重入梯度检查点；同结构热启动直接严格重载，避免并存两个基座。原权重和线上服务不替换。

训练产物进入同批次`training/<suite_id>_extractor_384`、`_extractor_8192`、`_case_384`、`_case_8192`。套件评估进入`evaluation/<suite_id>/`，包含源哈希、覆盖、预检、验证选择、四组预测、9属性/病原逐值、长短病例分组、耗时、逐项错误及实际重载凭据。

报告生成实现[long_context_report.py](../../emr_annotation/evaluation/long_context_report.py)与[维护模板](../../emr_annotation/evaluation/templates/long_context_report.jsx)。源指标、报告快照、患者分组配对bootstrap及病例审查材料在新`delivery/<run_id>/`。网页沿用Data共享报告组件和来源审查，不修改运行时。当前训练记录是`evaluation/run_long_context_002`；`run_long_context_001`为保留的microbatch=1中断试跑。E盘output中的入口联接指向D盘实际目标，备份须同时保存目标。

## 验收边界

本批测试已经用于开发，只作诊断；选模、阈值和分支只用训练/验证，不改人工参考。实体严格micro F1与病例四分类macro F1分开报告，已知属性槽位正确率不冒充完整属性F1，真实关系只有正例时不报告完整关系精确率/F1。bootstrap按患者组重采样，仅提示本批不稳定性，不构成独立验收。

模型的8192容量、实际8K反向通过、离线测试、重载一致及模型效果是不同证据。当前目标仍分别争取80%—85%，只有本次实测支持才陈述改善；最终验收需新真实批次。

## 本轮完成状态

2026-10-12，`evaluation/run_long_context_002`已完成四组评估及8192组件实际重建，27例预测全部一致；长窗成功重试阶段为`training/run_long_context_002_retry_extractor_8192`和`_retry_case_8192`。原中断长窗目录保留，没有覆盖。

配对重训开发实体F1为384的76.15%与8192的77.58%，病例macro F1为46.35%与52.99%。长窗已知正例关系召回更高，但误报更多、病原属性正确数下降；两组验证都仍倾向384，且未超过当前默认组合。原权重仅放宽推理为66.87%，不能以修改推理参数替代长窗适配。独立验收目标没有完成，不替换默认方案。

上述病例分数指另训后由验证选中的融合头。附带直接病例头开发macro F1为71.32%与77.08%，但验证仅38.06%与39.78%，未据开发较高分数改选；两组直接头开发准确率都为22/27。直接头的完整类别、置信度与病例错误也保留为探索诊断，不遗漏这条可能有价值的长文本信号。

可直接核查的训练曝光变化是：真实窗口424→129，合成窗口仍1000；固定权重的名义合成监督占比4.50%→13.42%。尚不能认定它或注意力稀释是已验证效果原因。下述第二轮已核查按病例归一窗口损失。

完整报告、分项表与两个错分页面为同批次`delivery/run_long_context_002/`；本地预览`http://127.0.0.1:4191/report_app/dist/?view=1`。重训权重、输入哈希、源代码状态、验证选择、属性、关系和耗时证据均保留在对应stage，不把本轮结果称作线上服务验收。

## 继续试验：病例归一与全文表示

第二轮`evaluation/run_normalized_context_001`在两种窗口下同时启用`--normalize-document-loss --balanced-case --independent-case-checkpoint`。实体、属性、边界、关系损失除以病例窗口数；病例损失原本已除一次，避免重复归一。全局W/N恢复预期病例均值尺度。名义真实/合成权重两组均640/100；病例类别加权另计，不将名义比例称作实际梯度贡献。

类别权重只由训练类别与样本权重计算，明确乘到单病例CE上，避免单目标加权CE的mean约简抵消权重。独立病例checkpoint保存于抽取器`best_case/`，按病例验证macro F1选；主NER权重仍按实体验证选，并保留epoch 0基线。两轮同时改变多项训练策略，不能将差异当作单项因果证明。

| 第二轮方案 | 实体验证F1 | 实体开发F1 | 病例验证macro F1 | 病例开发macro F1 |
| --- | ---: | ---: | ---: | ---: |
| 384 | 88.68% | 76.44% | 44.74% | 46.10% |
| 8192 | 85.00% | 76.38% | 53.33% | 48.57% |

两组病例均选融合头，独立直接病例头验证38.06%与45.30%，没有超过融合头。384实体最佳是epoch 0，不能称作新训练增益；8192实际训练5轮，实体最佳epoch 2。8192漏报88→81、误报113→125，病原阳性已知槽位0/7，长窗仍未解决检测记录绑定。27例长窗流程实际重建预测全部一致。

另训`training/run_pooled_case_001`，用完全冻结的原始mmBERT在8192窗口下编码真实128例，比较首token、去除特殊token及重叠重复后的全文平均表示，以及两者加临床线索的小型LR分类器。16个候选只按患者3折OOF与真实验证的macro F1均值选配置，各折内拟合缩放/分类器；此病例头没有使用合成数据。所选全文平均表示C=0.3，OOF **52.98%**、验证**51.34%**、开发**58.04%**。同C首token的验证42.57%，平均表示改善约8.8个百分点，但仍未超过现有病例组件验证60%。

复现小分类器入口[train_pooled_case.py](../../modernbert_ml_backend/train_pooled_case.py)与[predict_pooled_case.py](../../modernbert_ml_backend/predict_pooled_case.py)：分别使用`--data-dir --base-model --output-dir`和`--checkpoint --tasks --output`；实际参数以各CLI帮助和回执为准。重载时校验基础模型与任务头哈希，预测只读task_id/text。`evaluation/run_pooled_reload_001`实际重新加载编码器与分类器，27例类别及概率完全一致；3折患者无重叠，128例各一次折外预测。

两轮实体和病例试验未超过当前默认组件的验证表现，保留默认实体组合开发82.55%、病例59.00%。两轮比较、全部9属性、病原逐值、患者差异、直接头诊断和平均表示候选见`delivery/run_context_followup_001/`，预览`http://127.0.0.1:4192/report_app/dist/?view=1`。原人工参考和旧报告保留，80%—85%独立验收目标仍未完成。
