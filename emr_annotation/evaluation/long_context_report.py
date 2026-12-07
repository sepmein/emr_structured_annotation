"""Source-backed comparison report for paired mmBERT context experiments."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

from emr_annotation.training_data.schema_multitask import sha256, write_json
from emr_annotation.evaluation.entity_predictions import normalize_records, score_run
from emr_annotation.evaluation.case_classification import case_metrics
from emr_annotation.evaluation.model_error_audit import inspect, render


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def pct(value):
    return '尚未完成' if value is None else f'{value*100:.2f}%'


def entity_counts(reference, prediction):
    labels={e['label'] for row in (reference,prediction) for e in row['entities']}
    gold=normalize_records([reference],labels,reference=True,source='reference')
    pred=normalize_records([prediction],labels,reference=False,source='prediction')
    score=score_run(gold,pred,{'schema':sorted(labels)})['overall']['micro']
    return score['tp'],score['fp'],score['fn']


def paired_bootstrap(reference, before, after, iterations=2000):
    b = {r['task_id']:r for r in before};a = {r['task_id']:r for r in after}
    groups = {}
    for row in reference:
        group = groups.setdefault(row['patient_id'],[[0,0,0],[0,0,0]])
        for side,pred in enumerate((b,a)):
            group[side] = [x+y for x,y in zip(group[side],entity_counts(row,pred[row['task_id']]))]
    keys = list(groups);rng = random.Random(42);values=[]
    for _ in range(iterations):
        sampled = rng.choices(keys,k=len(keys));totals=[[0,0,0],[0,0,0]]
        for k in sampled:
            for side in (0,1):
                totals[side]=[x+y for x,y in zip(totals[side],groups[k][side])]
        scores=[2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0. for tp,fp,fn in totals]
        values.append(scores[1]-scores[0])
    values.sort()
    return dict(unit='patient cluster',patient_groups=len(keys),iterations=iterations,seed=42,
                delta_f1_interval_95=[values[int(iterations*.025)],values[int(iterations*.975)-1]],
                scope='Exploratory paired bootstrap on already-used development cases; not independent validation or proof of causality')


def build(args):
    suite=Path(args.suite_dir);out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    batch=suite.parents[1];data=args.data_dir
    receipt=read(suite/'suite_receipt.json');length=read(suite/'length_audit.json')
    completed=receipt['status']=='completed'
    normalized=receipt.get('protocol_options',{}).get('normalize_document_loss',False)
    if not completed and not args.partial:
        raise ValueError('The suite is not complete; use --partial to build an explicitly unfinished preview')
    comparison=read(suite/'comparison.json') if (suite/'comparison.json').exists() else {}
    selection=read(suite/'selection.json') if (suite/'selection.json').exists() else None
    queries={};sources=set()
    def query(key,rows,paths,definition,ids):
        paths=[Path(p) for p in paths if Path(p).exists()];sources.update(paths)
        queries[key]=dict(label=key,rows=rows,source=dict(kind='file',label='冻结患者划分与本次实际运行',
            files=[dict(path=str(p.resolve()),name=p.name,sha256=sha256(p)) for p in paths],
            metricDefinitions=[dict(label=key+'口径',definition=definition,componentIds=ids,
                                    sourceLineage=[dict(files=[str(p.resolve()) for p in paths])])]),
            methods=[dict(language='python',code='Reproduce with python -m emr_annotation.evaluation.long_context_report using the paths in report_manifest.json; frozen reference is read-only.')])
    names={'initial_384':'原权重 · 384','initial_inference_8192':'原权重 · 只放宽推理至8192',
           'retrained_384':'配对重训 · 384','retrained_8192':'配对重训 · 8192'}
    entity_rows=[];case_rows=[];direct_rows=[];latency=[];attributes=[];detection=[];groups=[]
    paths=[suite/'comparison.json',suite/'selection.json']
    for key,label in names.items():
        m=comparison.get(key);v=None;component=None
        if key.startswith('retrained') and selection:
            component=selection['components'][key.split('_')[-1]];v=component['validation_entity_f1']
        entity_row=dict(model=label,short={'initial_384':'原384','initial_inference_8192':'仅推理8K','retrained_384':'重训384','retrained_8192':'重训8K'}[key],
             validation_f1=v,**(m['entities'] if m else dict(f1=None,precision=None,recall=None,tp=None,fp=None,fn=None)))
        entity_row['status']='完成' if m else '尚未完成'
        entity_rows.append(entity_row)
        if key.startswith('retrained'):
            case_rows.append(dict(model=label,branch=component['selected_case_branch'] if component else None,
                 validation_f1=component['validation_case_f1'] if component else None,
                 macro_f1=m['selected_case']['macro_f1'] if m else None,accuracy=m['selected_case']['accuracy'] if m else None,
                 direct_case_f1=m['direct_case']['macro_f1_supported'] if m else None))
            if component:
                val_path=Path(component['extractor'])/'validation_metrics.json'
                paths.append(val_path)
                direct_rows.append(dict(model=label,validation_f1=read(val_path)['case']['macro_f1_supported'],
                   macro_f1=m['direct_case']['macro_f1_supported'] if m else None,
                   accuracy=m['direct_case']['accuracy'] if m else None,
                   selected=False,status='探索诊断；非验证所选病例头'))
        if not m:continue
        latency.append(dict(model=label,total_seconds=m['total_inference_ms']/1000,p50_ms=m['p50_ms'],p95_ms=m['p95_ms'],windows=m['windows']))
        if key.startswith('retrained'):
            for field,am in m['attributes'].items():
                attributes.append(dict(model=label,field=field,support=am['support'],correct=am['correct'],accuracy=am['end_to_end_known_slot_accuracy']))
            for field,dm in m['detection']['fields'].items():
                for choice in dm['choices']:
                    detection.append(dict(model=label,field=field,option=choice['option'],support=choice['support'],correct=choice['correct'],recall=choice['known_slot_recall']))
            for group,gm in m['length_groups'].items():
                groups.append(dict(model=label,group='短病例（≤382内容token）' if group.startswith('short') else '长病例（>382内容token）',cases=gm['cases'],**gm['entities']))
    query('entities',entity_rows,paths,'27例已使用的开发诊断病例，414个参考实体；严格字符起止位置和标签完全匹配。F1=2TP/(2TP+FP+FN)。两轮配对重训按各自真实验证选epoch与阈值。',['summary','results','entity-chart','entity-table'])
    query('cases',case_rows,paths,'病例四分类macro F1为四类F1算术平均。两组使用相同分层融合任务头和训练设置，每组先按验证选择分支，再读开发测试。训练特征非患者折外。',['summary','results','case-chart','case-table'])
    query('direct_cases',direct_rows,paths,'同一NER验证最佳checkpoint附带的直接病例头，未单独按病例验证选epoch。四类均有真实支持；开发分数不用于改选默认。',['summary','results','direct-case-table'])
    followups=[];followup_paths=[]
    previous=getattr(args,'previous_suite_dir',None)
    if previous:
        old=read(previous/'comparison.json');old_selection=read(previous/'selection.json')
        followup_paths+=[previous/'comparison.json',previous/'selection.json']
        for size in ('384','8192'):
            m=old['retrained_'+size];part=old_selection['components'][size]
            followups.append(dict(round='第一轮：固定窗口权重',window=size,entity_f1=m['entities']['f1'],
                validation_entity_f1=part['validation_entity_f1'],case_f1=m['selected_case']['macro_f1'],
                validation_case_f1=part['validation_case_f1'],direct_case_f1=m['direct_case']['macro_f1_supported']))
    if normalized and comparison:
        for size in ('384','8192'):
            m=comparison['retrained_'+size];part=selection['components'][size]
            followups.append(dict(round='第二轮：病例归一＋类别加权',window=size,entity_f1=m['entities']['f1'],
                validation_entity_f1=part['validation_entity_f1'],case_f1=m['selected_case']['macro_f1'],
                validation_case_f1=part['validation_case_f1'],direct_case_f1=m['direct_case']['macro_f1_supported']))
        followup_paths+=paths
    query('rounds',followups,followup_paths,'每轮内部对照使用相同训练策略；两轮间同时改变病例归一、类别加权、按病例独立选权重和保留epoch0，不能把差异归因于单项因素。',['summary','results','round-table'])
    pooled=getattr(args,'pooled_case_dir',None);pooled_candidates=[]
    if pooled:
        pc=read(pooled/'model_config.json');pm=read(pooled/'test_metrics.json')
        for item in read(pooled/'validation_candidates.json'):
            chosen=item['kind']==pc['selected']['kind'] and item['C']==pc['selected']['C']
            pooled_candidates.append(dict(pool=item['kind'],C=item['C'],oof=item['oof']['macro_f1'],
                validation_f1=item['validation']['macro_f1'],score=item['score'],selected=chosen,
                test_f1=pm['macro_f1'] if chosen else None))
    query('pooling',pooled_candidates,[pooled/'model_config.json',pooled/'test_metrics.json',pooled/'validation_candidates.json',pooled/'experiment_receipt.json',pooled/'patient_folds.json'] if pooled else [],
          '原始预训练mmBERT完全冻结，真实128例训练，患者3折内拟合缩放及LR，按OOF与真实验证macro F1均值选配置。只有所选分支读取开发测试，不给未测分支补0。',['summary','tools','results','pool-table'])
    query('latency',latency,paths,'本地逐病例完整分词、GPU编码和解码计时；单次测试，可能有缓存/调度波动。包含模型推理，不是在线服务QPS。',['results','latency-table'])
    query('attributes',attributes,paths,'9个关联属性按有值的人工参考槽位评分；实体严格不匹配算错。不是完整属性精确率或F1。',['guide','results','attribute-table'])
    query('detection',detection,paths,'病原体属性逐值已知参考召回。没有支持时为null；多数原文未说明不能验收具体标本能力。',['guide','results','detection-table'])
    query('groups',groups,paths,'按内容token是否超过382区分长短病例；实体各组F1独立计算，不对病例F1简单取平均。',['summary','results','group-table'])
    existing_entity=batch/'training/run_combined_evidence_001/test_metrics.json'
    existing_case=batch/'evaluation/run_modular_002/test_predictions.json'
    existing_entity_val=batch/'training/run_combined_evidence_001/validation_metrics.json'
    existing_case_cfg=batch/'evaluation/run_modular_002/model_config.json'
    if existing_entity.exists() and existing_case.exists():
        refs=read(data/'test.json');options=read(data/'schema.json')['fields']['case_decision']['options']
        existing_map={r['task_id']:r for r in read(existing_case)}
        existing_macro=case_metrics([options.index(r['case_decision']) for r in refs],
            [options.index(existing_map[r['task_id']]['case_decision']) for r in refs],options)['macro_f1']
        existing_f1=read(existing_entity)['entities']['overall']['micro']['f1']
        query('baseline',[dict(model='现有候选补全＋原文约束组合',entity_f1=existing_f1,case_f1=existing_macro,
                   validation_entity_f1=read(existing_entity_val)['entities']['overall']['micro']['f1'],
                   validation_case_f1=read(existing_case_cfg)['selected_case']['validation_macro_f1'])],
              [existing_entity,existing_case,existing_entity_val,existing_case_cfg,data/'test.json'],
              '现有组合流程包括学习候选与原文约束，病例有独立专用抽取器；与纯8K抽取器不是上下文单因素消融，仅用于是否替换的现状参考。',['summary','next','baseline-table'])
    else:
        query('baseline',[],[],'未读取到现有组合基准，不填造比较值。',['next','baseline-table'])
    length_rows=[]
    for split,m in length['splits'].items():
        for size in ('384','8192'):
            w=m['windows'][size]
            length_rows.append(dict(split={'train':'训练','validation':'验证','test':'开发测试'}[split],window=int(size),
                 real_cases=m['real_cases'],synthetic_cases=m['synthetic_cases'],max_tokens=m['max_tokens'],windows=w['windows'],
                 entities=w['entities'],covered=w['entities_covered_by_any_window'],unrepresentable=w['unrepresentable_entities']))
    query('lengths',length_rows,[suite/'length_audit.json'],'max_length包含两个特殊token；相邻超长窗口重叠96。全部病例全文覆盖，最大实体宽度仍48 token。窗口重复的监督次数不同。',['construction','annotation','length-table'])
    preflight=read(suite/'preflight.json')
    query('runtime',[dict(tokens=preflight['full_context_tokens'],batch_size=preflight['batch_size'],peak_gib=preflight['peak_gpu_allocated_bytes']/1024**3,
          backward_finite=preflight['backward_gradients_finite'],same_span_outputs=preflight['span_equivalence']['output_exact'])],
          [suite/'preflight.json'],'真实最长训练病例构成的完整8192-token前向和反向；跨度计算与原实现输出、梯度等价。预检峰值不包含完整AdamW状态或全轮验证。',['tools','runtime-table'])
    exposure_path=suite/'context_exposure.json'
    exposure=read(exposure_path) if exposure_path.exists() else None
    exposure_rows=[dict(window=int(k),basis='按窗口',**v) for k,v in exposure['arms'].items()] if exposure else []
    exposure_sources=[exposure_path,data/'train.json',suite/'length_audit.json']
    exposure_definition='每轮窗口数乘以固定真实/合成样本权重得到名义监督权重，未估计实际梯度贡献。合成样本125内容token以内，各组均1000窗口。'
    if normalized and selection:
        exposure_rows=[]
        for size,part in selection['components'].items():
            training_receipt=Path(part['extractor'])/'experiment_receipt.json'
            parameters=read(training_receipt)['parameters']
            real_weight=length['splits']['train']['real_cases']*parameters['real_weight']
            synthetic_weight=length['splits']['train']['synthetic_cases']*parameters['synthetic_weight']
            exposure_rows.append(dict(window=int(size),basis='按病例归一',nominal_real_weight=real_weight,
                nominal_synthetic_weight=synthetic_weight,
                nominal_synthetic_weight_fraction=synthetic_weight/(real_weight+synthetic_weight)))
            exposure_sources.append(training_receipt)
        exposure_definition='实体等损失除以病例窗口数后，名义真实权重=真实病例数×训练权重，合成同理；两组均640/100，合成占13.51%。全局W/N同时缩放两类，不改变比例。病例类别加权另计；此表不估计实际梯度贡献。'
    query('exposure',exposure_rows,exposure_sources,exposure_definition,['tools','exposure-table','next'])
    analysis={};case_changes=[]
    if completed:
        refs=read(data/'test.json');before=read(suite/'retrained_384/predictions.json');after=read(suite/'retrained_8192/predictions.json')
        bp={r['task_id']:r for r in before};ap={r['task_id']:r for r in after}
        for row in refs:
            b=bp[row['task_id']];a=ap[row['task_id']];bc=entity_counts(row,b);ac=entity_counts(row,a)
            case_changes.append(dict(task_id=row['task_id'],reference=row['case_decision'],before=b['case_decision'],after=a['case_decision'],
                before_errors=bc[1]+bc[2],after_errors=ac[1]+ac[2],entity_error_change=ac[1]+ac[2]-bc[1]-bc[2],
                before_case_correct=b['case_decision']==row['case_decision'],after_case_correct=a['case_decision']==row['case_decision']))
        analysis['paired_patient_bootstrap']=paired_bootstrap(refs,before,after)
        analysis['case_changes']=case_changes
        write_json(out/'paired_analysis.json',analysis)
        train=read(data/'train.json');schema=read(data/'schema.json');options=schema['fields']['case_decision']['options']
        for size in ('384','8192'):
            predictions=read(suite/f'retrained_{size}/predictions.json')
            view_summary,ledger,case_rows_view=inspect(refs,predictions,schema,train)
            (out/f'review_{size}.html').write_text(render(view_summary,ledger,case_rows_view,f'{size}验证所选融合头'),encoding='utf-8')
            direct=[]
            for prediction in predictions:
                prediction=dict(prediction)
                probabilities=prediction['text_case_probabilities']
                prediction['case_decision']=schema['fields']['case_decision']['options'][max(range(4),key=probabilities.__getitem__)]
                prediction['case_probabilities']=dict(zip(schema['fields']['case_decision']['options'],probabilities))
                direct.append(prediction)
            write_json(out/f'direct_case_predictions_{size}.json',direct)
            view_summary,ledger,case_rows_view=inspect(refs,direct,schema,train)
            (out/f'review_direct_{size}.html').write_text(render(view_summary,ledger,case_rows_view,f'{size}直接病例头（未选用）'),encoding='utf-8')
            observed=case_metrics([options.index(r['case_decision']) for r in refs],[options.index(r['case_decision']) for r in direct],options)['macro_f1']
            if abs(observed-comparison[f'retrained_{size}']['direct_case']['macro_f1_supported'])>1e-12:
                raise ValueError('Direct case reconstruction differs from original evaluation')
        b=comparison['retrained_384'];a=comparison['retrained_8192'];delta=(a['entities']['f1']-b['entities']['f1'])*100
        summary=f"8192已完成真实训练、验证选模和重载。配对重训实体F1：384为{pct(b['entities']['f1'])}，8192为{pct(a['entities']['f1'])}，差值{delta:+.2f}个百分点；病例分类分别为{pct(b['selected_case']['macro_f1'])}和{pct(a['selected_case']['macro_f1'])}。\n\n仅把原384权重的推理窗口放宽，实体F1为{pct(comparison['initial_inference_8192']['entities']['f1'])}；原权重384为{pct(comparison['initial_384']['entities']['f1'])}。这与长窗口重训是不同的对照。\n\n8K减少漏报，却增加误报、降低检测属性表现，尚不足以替换现有方案。新两组按验证都选择384；没有据开发测试最高值改选。全部27例开发测试可单窗读取，但本批已用于开发，独立新真实批次仍需验收。"
        summary+=f"\n\n直接病例头的开发macro F1为{pct(b['direct_case']['macro_f1_supported'])}→{pct(a['direct_case']['macro_f1_supported'])}，但验证仅{pct(direct_rows[0]['validation_f1'])}→{pct(direct_rows[1]['validation_f1'])}。这是保留的探索信号，未据较高开发分数切换默认分类器。"
        ci=analysis['paired_patient_bootstrap']['delta_f1_interval_95']
        results_text=f"## 五、实测对照\n\n实体micro F1差值的患者分组配对bootstrap区间为[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]个百分点（2000次，{analysis['paired_patient_bootstrap']['patient_groups']}个患者组）。它反映本批抽样不稳定性，不能当作新批次验收。\n\n误报{b['entities']['fp']}→{a['entities']['fp']}，漏报{b['entities']['fn']}→{a['entities']['fn']}；已知正例关系召回{pct(b['relations']['known_positive_recall'])}→{pct(a['relations']['known_positive_recall'])}，完整关系P/F1没有负例参考，仍不可报告。下方同时保留全部9个属性、病原检测逐值与长短病例分组结果。\n\n[384重训逐项错分清单](../../review_384.html) · [8192重训逐项错分清单](../../review_8192.html)"
        dc=a['direct_case']['per_class'];support=a['direct_case']['support']
        results_text+=f"\n\n[384直接病例头错分诊断](../../review_direct_384.html) · [8192直接病例头错分诊断](../../review_direct_8192.html)\n\n直接病例头和另训融合头分开报告。8K附带直接头的目标病例{dc['目标病例信号']['tp']}/{dc['目标病例信号']['support']}、待复核{dc['待专业复核']['tp']}/{dc['待专业复核']['support']}命中。两组直接头开发准确率为{pct(b['direct_case']['accuracy'])}和{pct(a['direct_case']['accuracy'])}（各{support}例）；macro F1与准确率是不同口径。"
    else:
        summary='8192 token完整前向与反向已通过。两组模型从相同权重开始，沿用冻结的128条真实训练病例、1000条合成训练样本和27条验证病例；长文本与短窗口正在进行配对重训。尚无本轮最终效果，待完成后在同一页面更新。'
        results_text='## 五、实测对照\n\n当前训练与病例头比较尚未完成。空值表示尚无实测结果，不表示0分。选模完成并保存后才运行开发测试。'
    query('paired',case_changes,[out/'paired_analysis.json',data/'test.json',suite/'retrained_384/predictions.json',suite/'retrained_8192/predictions.json'],'逐病例对比参考类别、两组预测与实体误报漏报；错误变化为8192错误数减384错误数。',['results','paired-table'])
    sections=[dict(id='construction',title='一、建设思路',queryIds=['lengths'],text='## 一、建设思路\n\n使用mmBERT-base原生8192 token能力，让长病例的不同段落在同一次编码中交互。保持原49类跨度头、9个属性头、5类关系及病例四分类，不与原版ModernBERT比较。\n\n原384方案覆盖几乎全部实体位置；本次主要检验上下文及跨窗口证据，而非从截断数据中恢复大量漏掉的实体。仍保留48-token实体宽度与字符边界修正。'),
      dict(id='guide',title='二、标注与属性口径',queryIds=['attributes','detection'],text='## 二、标注与属性口径\n\n原人工裁决、Schema和患者划分保持。检验阳性/阴性、标本与方法分别保留9属性中的对应头；缺失标注不当阴性。具体标本仅少量真实支持，长上下文不会自动补足参考多样性。\n\n本次配对主比较使用模型直接输出；此前学习候选补全与原文规则组成的82.55%是另一个组合流程，不能作为纯384模型分数与8K直接输出做因果比较。'),
      dict(id='tools',title='三、工具与训练设置',queryIds=['runtime'],text='## 三、工具与训练设置\n\n两组从同一已训练384权重继续微调；这比较“继续短窗微调”和“长窗适配”，并非两组从随机任务头开始。最大8轮，seed 42，后12层微调，编码器/任务头学习率3e-6/1e-4，真实/合成权重5/0.1，难负例权重2，有效批量8。两组均使用梯度检查点与bf16。\n\n训练窗口数量、每轮更新次数和局部难负例池随窗口长度变化，因此这是实际流程的配对比较，不能把全部变化严格归因于上下文长度单一机制。病例头分别重训，采用相同分层融合架构与参数，由验证选分支；训练证据还不是患者完整折外抽取。\n\n[mmBERT官方模型卡](https://huggingface.co/jhu-clsp/mmBERT-base)声明最大序列8192，本地配置一致。首个microbatch=1试跑保留为中断记录；本轮microbatch=4已完成8K预检。'),
      dict(id='annotation',title='四、数据与覆盖',queryIds=['lengths'],text='## 四、数据与覆盖\n\n182条人工审查病例沿用128/27/27真实划分，1000条规则生成样本只入训练。36条真实训练病例超过原窗口；其中最长约1.59万内容token，需要两个8K窗口。验证最长7388、开发测试最长6230，均可在8192以内单窗编码。\n\n两种方式保留全文和不可表示实体的评分分母；没有把实体最大宽度48 token改成8192。关系正例窗口监督数包含重叠重复，不能解释为独立正例增减。'),
      dict(id='results',title='五、实测对照',queryIds=['entities','cases','direct_cases','groups','attributes','detection','latency','paired'],text=results_text),
      dict(id='next',title='六、局限与下一步',queryIds=['cases','groups'],text='## 六、局限与下一步\n\n保留按验证选择的组件与所有历史运行，不根据已使用的开发测试改阈值。长上下文能否改善项目目标以本次实测为准；病例少数类、具体检测属性与数据分布不足仍需真实数据补充。\n\n接下来依据长短病例、各标签与属性的变化决定是否采用8K，再用患者折外训练特征和未参与开发的新真实批次验收实体micro F1与病例macro F1各80%—85%。本轮没有替换Label Studio在线服务，也没有重写任何人工裁决。')]
    if exposure:
        section=next(s for s in sections if s['id']=='tools')
        section['queryIds'].append('exposure')
        section['text']+='\n\n切窗还改变训练曝光：真实训练窗口424→129，合成窗口仍1000。按固定权重计算，名义合成监督占比4.50%→13.42%。这是可直接核查的配比变化，但不是实际梯度贡献或已证明的效果原因。'
        next_section=next(s for s in sections if s['id']=='next')
        next_section['queryIds'].append('exposure')
        next_section['text']+='\n\n下一项应按病例归一化窗口损失并核对真实/合成有效配比，再对比短窗与长窗，才能更好区分上下文能力与训练曝光变化。本轮结果不能证明mmBERT的长文本能力无效。'
    if normalized:
        summary=f"继续完成了病例归一化、病例类别加权、实体/病例独立保存权重的第二轮配对试验。实体开发F1：384为{pct(comparison['retrained_384']['entities']['f1'])}，8192为{pct(comparison['retrained_8192']['entities']['f1'])}；验证仍倾向384。病例融合开发macro F1为{pct(comparison['retrained_384']['selected_case']['macro_f1'])}与{pct(comparison['retrained_8192']['selected_case']['macro_f1'])}，本轮验证倾向8192，但尚未超过现有病例组件的0.60。\n\n第二轮没有解决泛化问题。384实体权重保留epoch 0，表示后续训练未超过原验证分数，不能将其结果写成新训练提升。两轮直接病例头的较高开发分数也未用于改选默认。"
        next(s for s in sections if s['id']=='tools')['text']='## 三、工具与训练设置\n\n两组从同一384权重开始，保持8轮上限、seed 42、后12层、学习率3e-6/1e-4、真实/合成权重5/0.1、有效批量8与bf16检查点。实体、属性、边界及关系损失按病例窗口数归一；病例损失原本已经归一，避免重复除。W/N修正保持预期病例均值尺度。\n\n病例类别权重仅由训练标签与样本权重计算，并明确乘到单病例交叉熵上。新增独立病例最佳checkpoint，同时保留epoch 0防止继续训练退步。每组在直接病例头与同结构融合头之间按验证选择；所有选择先保存再读取开发测试。'
        next(s for s in sections if s['id']=='tools')['queryIds']=['runtime','rounds','pooling','exposure']
        next(s for s in sections if s['id']=='tools')['text']+='\n\n归一后的名义真实/合成监督权重均为640/100，合成占13.51%；它不等于实际梯度占比。两组独立病例最佳头的验证F1为38.06%和45.30%，仍低于各自融合头，因此没有被选用。'
        next(s for s in sections if s['id']=='next')['text']='## 六、局限与下一步\n\n两轮配对试验与全文平均表示小模型均保留完整凭据。校正窗口曝光后没有突破，因此曝光差异只能解释比较口径，不能当作已证明的全部错分原因。病例仍有少数类、类别语义和真实标注覆盖不足；具体检测属性也没有靠长窗自动改善。\n\n保留目前默认组件。下一项应先核查训练/验证中待专业复核、信息不足与非目标的边界，并对实体检测记录的上下文绑定和任务查询表示做有针对性的设计；独立新真实批次仍是验收前提。保留80%—85%目标，不把较高开发分数改选为默认或宣布达标。'
        next(s for s in sections if s['id']=='next')['queryIds']=['cases','rounds','pooling']
    if pooled:
        summary+=f"\n\n新增冻结8K编码器平均池化＋小型分类器，患者折外F1 {pct(pc['selected']['oof']['macro_f1'])}、验证{pct(pc['selected']['validation']['macro_f1'])}、开发{pct(pm['macro_f1'])}，验证不足以替代现有模型。"
    if followups:
        next(s for s in sections if s['id']=='results')['queryIds']+=['rounds','pooling']
    if completed and queries['baseline']['rows']:
        next_section=next(s for s in sections if s['id']=='next')
        next_section['queryIds'].append('baseline')
        next_section['text']+=f'\n\n现有组合流程实体F1 {pct(existing_f1)}、病例macro F1 {pct(existing_macro)}，继续保留为当前方案。新两组的验证实体及病例分数都未超过各自现有组件，因此不替换默认权重；组合流程含额外候选和原文约束，不能把其82.55%当纯窗口消融基线。'
    snapshot=dict(surface='report',title=('两轮长窗适配尚未超过现有方案' if normalized else '8K提高召回，尚不足以替换当前方案') if completed else 'mmBERT长文本对照正在训练',
        status='human_reviewed_development_diagnostic',generatedAt=datetime.now(timezone.utc).isoformat(),
        buildStatus='complete' if completed else 'creating',filters=[],report=dict(asOf='2026-10-12',summary=summary,sections=sections),queries=queries)
    app_data=out/'report_app/src/data.json'
    if app_data.exists():
        snapshot['id']=read(app_data)['id']
    write_json(out/'reviewed_snapshot.json',snapshot)
    (out/'report.md').write_text('# '+snapshot['title']+'\n\n'+summary+'\n\n'+'\n\n'.join(s['text'] for s in sections),encoding='utf-8')
    sources.update([suite/'suite_receipt.json',suite/'preflight.json'])
    write_json(out/'report_manifest.json',dict(status='completed' if completed else 'creating',
        inputs=dict(suite_dir=str(suite.resolve()),data_dir=str(data.resolve()),output_dir=str(out.resolve()),
                    previous_suite_dir=str(previous.resolve()) if previous else None,
                    pooled_case_dir=str(pooled.resolve()) if pooled else None),
        source_sha256={str(p.resolve()):sha256(p) for p in sources},code_sha256=sha256(Path(__file__))))
    print('LONG_CONTEXT_REPORT',out,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('suite-dir','data-dir','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--previous-suite-dir',type=Path)
    parser.add_argument('--pooled-case-dir',type=Path)
    build(parser.parse_args())


if __name__=='__main__':
    main()
