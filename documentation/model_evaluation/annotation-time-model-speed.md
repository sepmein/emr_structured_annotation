# 标注记录耗时、病历长度与当前模型速度

本流程分析现有双人标注导出，不修改原始数据，也不训练或替换模型。外部输入仍放data，数值、图表、CSV和回执放output新运行。

## 原始导出整合与记录耗时

实现为[annotation_timing.py](../../emr_annotation/annotation_analysis/annotation_timing.py)，复用现有`trial_batch.integrate`：相同项目/任务的多个容器，先核对原文与实际提交内容；存在冲突则不自动选择最新答案。对同一annotation的lead_time再核对版本；耗时冲突、缺失、非正数、非有限值或布尔值均不进入耗时统计。

原文字符数按`len(data.text)`计算，不清洗、不截断。单次耗时分布按标注计算；长度相关按每例两人平均记录耗时计算，避免将两位标注人的相关记录当作两份独立病历。P50/P95用线性插值分位数，相关提供Pearson及平均秩并列处理的Spearman。极端值保留并另计数。

```powershell
python -m emr_annotation.annotation_analysis.annotation_timing `
  --input-dir data/batch_test_flight_20261010 `
  --output-dir output/visit_report_materials_20261012_v001/annotation_analysis/<新run_id>
```

输出`annotation_timing.json`保留来源哈希与整合谱系，`tasks_for_benchmark.json`只把任务ID和完全相同原文传给本地模型；后者是私有运行输入，不放入源码、测试或汇报。统计结果不证明纯人工、辅助模式或实际连续工时，不能用作节时倍率。

## 当前模型完整预测计时

入口[benchmark_error_driven.py](../../modernbert_ml_backend/benchmark_error_driven.py)，实现[error_driven_benchmark.py](../../modernbert_ml_backend/training/error_driven_benchmark.py)。CLI帮助不加载模型；真实执行使用已有ModernBERT独立环境。

```powershell
& modernbert_ml_backend/.venv/Scripts/python.exe modernbert_ml_backend/benchmark_error_driven.py `
  --model-dir output/schema_training_trial_20261011_v001/training/run_combined_evidence_001 `
  --input output/visit_report_materials_20261012_v001/annotation_analysis/<耗时run_id>/tasks_for_benchmark.json `
  --verify-input output/schema_training_trial_20261011_v001/training_data/run_hybrid_002/test.json `
  --output-dir output/visit_report_materials_20261012_v001/evaluation/<新run_id> `
  --repetitions 3
```

先校验当前选中组件，复用实际抽取、特征、分类序列化、候选补全及原文绑定函数。独立常驻适配器在计时前与实际重新加载的原推理路径核对实体、属性、关系、病例结论和类别概率。模型计算全部实际执行，不读取保存的预测答案。

权重常驻并预热短、最长输入；每轮随机顺序，单例串行，保留所有全文滑窗。CUDA计时前后同步；计入分词、编码、解码、特征融合与校正，权重加载、哈希、磁盘读写、网络与排队不计入。每例重复中位数再计算各长度组与全体P50/P95；所有原始复测保留。token数与窗口数独立记录，不把字符数当token。发现另一Python计算进程使用GPU时不进入测量；不停止其他任务。

输出为`model_speed.json`、各轮原始耗时及`benchmark_receipt.json`，记录硬件、计时范围、模型/代码/输入哈希、未提交状态及实际验证。该适配器用于离线测量，不声称已替换原Label Studio后端或完成HTTP服务验收。

## 图表与报告

生成器[annotation_time_report.py](../../emr_annotation/annotation_analysis/annotation_time_report.py)只在制图时导入matplotlib，读取上游已审计结果，按任务ID与原文哈希核对后输出图、SVG、无原文CSV及报告。

```powershell
python -m emr_annotation.annotation_analysis.annotation_time_report `
  --timing <annotation_timing.json> --speed <model_speed.json> `
  --output-dir output/visit_report_materials_20261012_v001/annotation_analysis/<新报告run_id>
```

分布图保留长尾，独立图的散点采用真实单位的对数轴。PPT采用可编辑图表及明确变换刻度，不混用计时范围。不同长度组样本数要同时呈现；单个长病例的P95不表示稳定总体估计。人工记录分钟与模型预测毫秒属于不同工作范围，不推算替代比例。指定通用大模型及同算力医院容量仍需同任务配对和持续负载实测。

## 本轮已完成运行

原始分析为`output/visit_report_materials_20261012_v001/annotation_analysis/run_timing_002/`；实际测速为同批`evaluation/run_model_speed_002/`；[完整图表及分长度结果](../../output/visit_report_materials_20261012_v001/annotation_analysis/run_timing_report_001/report.md)为同批`annotation_analysis/run_timing_report_001/`。`run_model_speed_001`在发现并行GPU训练后停止，未产生正式速度结果，保留中断回执；不能与完成运行混算。

模型计时由当前组合方案完成，已实际与新加载路径核对同例输出；权重和源码测量期间未变。原始复测、字符/token长度、窗口数、冻结输入及相关源哈希均在完成运行可查。参数、模型路径和环境见相应回执，不在维护页复制临时性能数字。
