# 第二批筛选样本与病例分类训练

使用独立后端环境，从仓库根目录执行。每次准备和训练使用新的目录编号。下例沿用已完成的 GPT 划分 gpt_002，训练前须具备原筛选清单、剔除包及该划分的训练回执。

```powershell
$py = 'modernbert_ml_backend/.venv/Scripts/python.exe'
$cli = 'modernbert_ml_backend/train_screened_adapter.py'
$data = 'screened_003'
$adapter = 'adapter_003'
& $py $cli --prepare --run-id $data --data-id $data
& $py modernbert_ml_backend/train_gpt_predictions.py --run-id $data --prepared-id $data
& $py $cli --run-id $adapter --data-id $data
& $py $cli --evaluate-joint --run-id $data --data-id $data
```

[准备模块](../../emr_annotation/training_data/screened_cases.py)核验筛选文件哈希和原划分，按筛选原因限额采样。排除原保留患者、重复文本及重复患者。训练集新增记录只保留训练所需文本、内部编号、弱分类和监督掩码，不带原始患者标识字段。文本仍按敏感数据管理。弱分类可能出错，特别是发热与呼吸症状的同次归属、既往与当前证据的区别、没有叙述但存在可解释检查的情形。弱标签权重为 0.35，实体和关系不监督。验证与测试沿用历史 GPT 参考，测试曾被查看，不能充当新独立医学验收。

## 两条训练路径

1. 联合训练从本批之前的长上下文 mmBERT 开始，微调编码器末四层和任务头。分别按联合指标与分类宏平均 F1 选模。推理沿用 predict_schema.py。
2. [分类训练](../../modernbert_ml_backend/training/screened_adapter.py)冻结本批之前的长上下文抽取器，使用文本生成预测证据，不输入参考实体。每个窗口保留首位置、正文均值及每 128 个 token 的均值。[分类网络](../../modernbert_ml_backend/modeling/case_adapter.py)比较首位置、注意力、分层、证据融合及组合五个候选。组合网络在窗口内和窗口间学习注意力，按病例监督，门控融合预测证据和指南措辞特征。分层头学习信息不足、信号和确定性的条件概率，内部辅助向量没有独立医学监督。另训只用 GPT 样本的组合头作为验证对照。

分类候选按验证宏平均 F1 选取，在相同验证集上通过负对数似然选温度。低于 0.6 的最大概率产生独立复核提示，阈值属探索设置。分类权重依赖原长上下文抽取器和基础权重，不能直接换成新联合模型。将仅含 task_id 和 text 的数组作为输入，输出路径须为新文件。

```powershell
& $py $cli --run-id $adapter --tasks $inputJson --output $outputJson
```

输出根目录为 output/second_batch_20261201，准备审计见 training_data 下的 audit.json，分类候选及结果见 training 下的 receipt.json，联合模型测试见 evaluation 下的 report.json。

## 追加十月首批数据

在仓库根目录沿用上面的后端解释器和 CLI。准备步骤核对原冻结文件哈希、两批 Schema、原患者及文本分组。人工记录必须唯一匹配到原始行，允许轻微脱敏差异，文本相似度至少 0.99。无法确认来源的训练记录跳过，留出记录匹配失败则停止。人工训练文本与 GPT 重复时保留人工版本。从剩余明确无关记录中每名患者最多取一条，弱监督权重 0.35。原筛选决定和原冻结划分保留。

```powershell
$data = 'merged_002'
$adapter = 'merged_adapter_002'
& $py $cli --merge-october --run-id $data --data-id $data
& $py modernbert_ml_backend/train_gpt_predictions.py --run-id $data --prepared-id $data
& $py $cli --run-id $adapter --data-id $data
& $py $cli --evaluate-joint --run-id $data --data-id $data
```

联合抽取器保留原 GPT 验证选模协议。独立分类器对两组验证宏平均 F1 等权取均值，温度根据合并验证集交叉熵确定。分类回执中 test 与 human_test 分开报告，baseline 为 adapter_002 在各组的重跑结果。联合抽取器另在 evaluation 下报告两组实体 F1。原冻结编码器曾使用首批人工训练数据，因此本次追加属于再次监督。两组历史测试均不能替代新患者的外部验证。
