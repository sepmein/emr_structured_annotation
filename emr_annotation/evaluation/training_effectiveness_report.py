"""Build a read-only, aggregate training-effectiveness report from local evidence.

No model loading, requests, reference edits, or medical text in the report snapshot.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from emr_annotation.evaluation.entity_predictions import normalize_records, score_run
from emr_annotation.evaluation.case_classification import case_metrics
from emr_annotation.evaluation.model_error_audit import inspect
from emr_annotation.evaluation.long_context_report import paired_bootstrap
from emr_annotation.training_data.schema_multitask import sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
FIELD_NAMES = {'finding_context':'存在状态', 'temporality':'时间属性', 'clinical_course':'病程变化',
               'conditional':'条件', 'hypothetical':'假设', 'experiencer':'主体',
               'test_result':'检验结果', 'specimen_type':'标本类型', 'detection_method':'检测方式'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def pct(value):
    return '不可评价' if value is None else f'{value:.2%}'


def error_counts(summary):
    """Distinct directions/categories, with no summing across clinical domains."""
    return {(r['direction'], r['category_name']): r['count']
            for r in summary['error_categories'] if r['domain'] == 'entity'}


def build(batch_dir, timing_dir, speed_dir, output_dir):
    batch, timing_dir, speed_dir, out = map(Path, (batch_dir, timing_dir, speed_dir, output_dir))
    if out.exists():
        raise ValueError('Use a new run_id; output directory already exists')
    out.mkdir(parents=True)
    sources = {}
    def load(path):
        path = Path(path)
        sources[path.resolve()] = sha256(path)
        return read(path)
    def source_name(path):
        path = Path(path).resolve()
        try:
            return path.relative_to(batch.resolve()).as_posix()
        except ValueError:
            return path.name
    queries = {}
    def query(key, rows, paths, definition, caveats=()):
        files = []
        for path in paths:
            path = Path(path).resolve()
            sources[path] = sha256(path)
            files.append(dict(name=source_name(path), sha256=sources[path]))
        queries[key] = dict(label=key, rows=rows, source=dict(kind='file', label='本地冻结参考与已保存运行',
            files=files, metricDefinitions=[dict(label='评价口径', definition=definition)], caveats=list(caveats)),
            methods=[dict(language='python', code='python -m emr_annotation.evaluation.training_effectiveness_report; exact input paths and hashes are in report_manifest.json.')])

    data = batch/'training_data/run_hybrid_002'
    freeze_dir = batch/'adjudication/run_human_freeze_001'
    freeze_path = freeze_dir/'freeze_manifest.json'
    freeze = load(freeze_path)
    frozen_checks = {}
    for name, info in freeze['outputs'].items():
        expected = info['sha256'] if isinstance(info, dict) else info
        path = freeze_dir/name
        frozen_checks[name] = sha256(path) == expected
        sources[path.resolve()] = sha256(path)
    if not all(frozen_checks.values()):
        raise ValueError('Frozen human reference changed')
    schema_path = data/'schema.json'
    schema = load(schema_path)
    split_path = data/'split_manifest.json'
    split_manifest = load(split_path)
    split_data = {name:load(data/(name+'.json')) for name in ['train','validation','test']}
    reference = split_data['test']
    labels = set(schema['labels'])
    gold = normalize_records(reference, labels, reference=True, source='frozen_human_reference')
    split_rows = []
    patients, texts = {}, {}
    for name, caption in [('train','训练'),('validation','验证'),('test','开发评估')]:
        real = [r for r in split_data[name] if not r.get('synthetic')]
        patients[name] = {str(r['patient_id']) for r in real}
        texts[name] = {r['text'] for r in real}
        split_rows.append(dict(split=caption, real_cases=len(real), synthetic_cases=len(split_data[name])-len(real),
                               patient_groups=len(patients[name])))
    for first, second in [('train','validation'),('train','test'),('validation','test')]:
        if patients[first] & patients[second] or texts[first] & texts[second]:
            raise ValueError('Patient or exact-text overlap')
    if any(r.get('synthetic') for name in ['validation','test'] for r in split_data[name]):
        raise ValueError('Synthetic evaluation reference')
    query('splits',split_rows,[split_path,freeze_path],
          '病例与患者组分别计数；真实数据按患者划分，合成数据只进入训练。',
          ['参考为人工确认，未获独立专家签署。','近重复审计尚未完成；开发评估病例已用于诊断。'])

    base = batch/'evaluation/run_modular_002'
    combined = batch/'training/run_combined_evidence_001'
    paths = [('regex','正则v0.1.0',batch/'evaluation/run_report_regex_20261012_001/regex_predictions.json'),
             ('baseline','纠错前模型',base/'extractor_predictions.json'),
             ('candidate','学习候选补全',batch/'training/run_context_001/test_predictions.json'),
             ('constraint','原文约束',batch/'training/run_explicit_evidence_001/test_predictions.json'),
             ('combined','当前组合方案',combined/'test_predictions.json')]
    predictions, scores, overall = {}, {}, []
    for key, label, path in paths:
        predictions[key] = load(path)
        normalized = normalize_records(predictions[key],labels,reference=False,source=key)
        if set(normalized) != set(gold):
            raise ValueError('Missing or extra prediction tasks: '+key)
        score = score_run(gold,normalized,schema['controls'])
        scores[key] = score
        overall.append(dict(version=label,version_id=key,**score['overall']['micro'],
                            macro_f1=score['overall']['macro_f1_supported_labels'],
                            supported_labels=score['overall']['supported_label_count']))
    existing_path = batch/'evaluation/run_report_regex_20261012_001/entity_comparison.json'
    existing = load(existing_path)
    for ours, saved in [('regex','regex'),('baseline','before'),('combined','after')]:
        if scores[ours]['overall']['micro'] != existing['runs'][saved]['overall']['micro']:
            raise ValueError('Saved comparison and recomputed entity counts disagree')
    query('overall',overall,[data/'test.json',schema_path]+[p for _,_,p in paths],
          '同一27例开发参考；严格字符起止与标签一对一匹配。micro F1=2TP/(2TP+FP+FN)。macro只平均有参考实体的类别，全部类别误报进入micro。',
          ['纠错前是已训练模型；组合方案包含训练与确定性约束，不能把全部收益归于新训练。'])
    label_rows, heatmap, support_rows = [], [], []
    support_counts = {name:Counter(e['label'] for r in rows if not r.get('synthetic') for e in r['entities'])
                      for name,rows in split_data.items()}
    group_by_label = {label:group for group,items in schema['controls'].items() for label in items}
    for label in schema['labels']:
        before, after = scores['baseline']['per_label'][label],scores['combined']['per_label'][label]
        label_rows.append(dict(label=label,group=group_by_label[label],support=after['support'],
            regex_f1=scores['regex']['per_label'][label]['f1'],before_f1=before['f1'],after_f1=after['f1'],
            delta_pp=(after['f1']-before['f1'])*100 if before['f1'] is not None and after['f1'] is not None else None,
            tp=after['tp'],fp=after['fp'],fn=after['fn']))
        for key,caption in [('regex','正则'),('baseline','纠错前'),('combined','组合方案')]:
            heatmap.append(dict(label=label,version=caption,F1Rate=scores[key]['per_label'][label]['f1'],support=after['support']))
        support_rows.append(dict(label=label,train=support_counts['train'][label],validation=support_counts['validation'][label],
                                 development=support_counts['test'][label]))
    label_rows.sort(key=lambda r:(-r['support'],r['label']))
    query('labels',label_rows,[data/'test.json',paths[0][2],paths[1][2],paths[-1][2]],
          '49类均保留。无参考类F1为空，仍统计误报；变化单位为百分点。')
    query('label_heatmap',heatmap,[data/'test.json',existing_path],
          '热力图颜色取严格实体F1；null为无参考，不能显示为0或100%。')
    query('label_support',support_rows,[data/(n+'.json') for n in split_data],
          '按真实病例中的参考实体数统计，排除合成训练样本。')

    case_base_path = base/'test_predictions.json'
    case_predictions = load(case_base_path)
    before_summary,_,_ = inspect(reference,predictions['baseline'],schema,case_predictions=case_predictions)
    after_summary,_,_ = inspect(reference,predictions['combined'],schema,case_predictions=case_predictions)
    existing_summary = load(batch/'delivery/run_error_driven_002/after_summary.json')
    if after_summary['attributes'] != existing_summary['attributes'] or after_summary['relations'] != existing_summary['relations']:
        raise ValueError('Recomputed attribute/relation audit differs from saved report')
    case_snapshot_path = batch/'delivery/run_error_driven_002/report_app/src/data.json'
    case_snapshot = load(case_snapshot_path)
    options = schema['fields']['case_decision']['options']
    def evaluate_cases(rows):
        by_id = {str(r['task_id']):r for r in rows}
        if set(by_id)!=set(gold) or len(by_id)!=len(rows):
            raise ValueError('Case task coverage mismatch')
        return case_metrics([options.index(r['case_decision']) for r in reference],
                            [options.index(by_id[str(r['task_id'])]['case_decision']) for r in reference],options)
    cases = []
    case_paths = [case_base_path]
    for i,saved in enumerate(case_snapshot['queries']['cases']['rows']):
        path = case_base_path if i==0 else batch/('training/'+['run_context_001','run_focused_case_001','run_clinical_cue_trees_002'][i-1]+'/test_case_predictions.json')
        result = evaluate_cases(case_predictions if i==0 else load(path))
        if abs(result['macro_f1']-saved['macro_f1'])>1e-12:
            raise ValueError('Case score mismatch')
        cases.append(dict(model=saved['model'],validation_f1=saved['validation_f1'],oof_f1=saved['oof_f1'],
                          macro_f1=result['macro_f1'],accuracy=result['accuracy'],selected=saved['selected']))
        case_paths.append(path)
    selected_case = evaluate_cases(case_predictions)
    query('cases',cases,[case_snapshot_path,data/'test.json']+case_paths,
          '四分类macro F1为有参考四类F1均值。按验证选择，不能按开发评估最高值选部署版本。原模型没有与新候选同口径的OOF。')
    query('case_classes',selected_case['per_class'],[case_base_path,data/'test.json'],
          '当前保留病例分类器的逐类精确率、召回率与F1，分母为该类参考病例。')
    matrix = {(r['reference'],r['prediction']):r['count'] for r in selected_case['confusion']}
    confusion = [dict(reference=a,prediction=b,count=matrix.get((a,b),0),
                      RecallRate=rate(matrix.get((a,b),0),sum(v for (x,_),v in matrix.items() if x==a))) for a in options for b in options]
    query('confusion',confusion,[case_base_path,data/'test.json'],
          '行是真实类别、列是预测类别。缺少的组合为结构性零；行归一比例分母是该真实类别病例数。')

    attributes, detection = [], []
    for field,caption in FIELD_NAMES.items():
        b,a = before_summary['attributes'].get(field,{}),after_summary['attributes'].get(field,{})
        support = a.get('support',0)
        matched = support-a.get('upstream_entity_error',0)
        attributes.append(dict(attribute=caption,support=support,before=b.get('correct'),after=a.get('correct'),
            beforeRate=rate(b.get('correct',0),support),afterRate=rate(a.get('correct',0),support),
            matched_entity_support=matched,conditionalRate=rate(a.get('correct',0),matched),
            upstream_errors=a.get('upstream_entity_error'),matched_errors=a.get('matched_attribute_error')))
    query('attributes',attributes,[data/'test.json',paths[1][2],paths[-1][2]],
          '已知参考槽位正确率：实体跨度、标签及属性值全部正确。条件正确率仅在预测实体已严格匹配的槽位计算，不等于人工实体条件下的能力。')
    for field in ['test_result','specimen_type','detection_method']:
        for a in after_summary['pathogen_attributes']['fields'][field]['choices']:
            b = next(r for r in before_summary['pathogen_attributes']['fields'][field]['choices'] if r['option']==a['option'])
            caption = {'positive':'阳性','negative':'阴性','unknown':'无法判断'}.get(a['option'],a['option'])
            detection.append(dict(field=FIELD_NAMES[field],option=caption,support=a['support'],before=b['correct'],after=a['correct'],
                                  beforeRate=rate(b['correct'],a['support']),afterRate=a['known_slot_recall']))
    query('detection',detection,[data/'test.json',paths[1][2],paths[-1][2]],
          '各属性值在已知参考槽位上的召回；不是完整预测记录精确率。无参考值为空。',
          ['阳性7处来自3位患者；具体标本仅1处参考，未命中。'])
    relations = [dict(version=caption,**s['relations']) for caption,s in [('纠错前',before_summary),('组合方案',after_summary)]]
    query('relations',relations,[data/'test.json',paths[1][2],paths[-1][2]],
          '已知正例严格命中要求两端实体跨度/标签、方向与关系类型一致。未确认完整负例，不能计算完整关系精确率/F1。')
    errors = [dict(error='误报',before=overall[1]['fp'],after=overall[-1]['fp']),
              dict(error='漏报',before=overall[1]['fn'],after=overall[-1]['fn'])]
    query('errors',errors,[paths[1][2],paths[-1][2],data/'test.json'],'严格实体FP、FN；每条错误不是一位独立患者。')
    bcounts,acounts = error_counts(before_summary),error_counts(after_summary)
    categories = [dict(category=('误报' if direction=='fp' else '漏报')+' · '+caption,
                       before=bcounts.get((direction,caption),0),after=acounts.get((direction,caption),0))
                  for direction,caption in sorted(bcounts.keys()|acounts.keys())]
    query('error_categories',categories,[paths[1][2],paths[-1][2],data/'test.json'],
          '按现有错误审计器的一对一残差归类；各方向数量与严格评分器一致。类别是直接观察，不自动证明原因。')
    bootstrap = paired_bootstrap(reference,predictions['baseline'],predictions['combined'])
    boot_rows = [dict(patient_groups=bootstrap['patient_groups'],iterations=bootstrap['iterations'],
                     delta_pp=(overall[-1]['f1']-overall[1]['f1'])*100,
                     lower_pp=bootstrap['delta_f1_interval_95'][0]*100,upper_pp=bootstrap['delta_f1_interval_95'][1]*100)]
    query('bootstrap',boot_rows,[data/'test.json',paths[1][2],paths[-1][2]],
          '患者组配对bootstrap，2000次，seed42；95%经验百分位区间，仅描述本批开发样本的差值波动。',
          ['区间不能消除开发集复用偏倚，也不是独立泛化或因果证明。'])

    ai_path = batch/'delivery/run_mmbert_002/report_app/src/data.json'
    ai_snapshot = load(ai_path)
    ai_scores = [{k:r[k] for k in ['model','entity_f1','case_macro_f1','tp','fp','fn','entity_support']}
                 for r in ai_snapshot['queries']['scores']['rows']]
    query('base_comparison',ai_scores,[ai_path],
          '历史AI样例参考上的基座配对试验，320个参考实体；与当前人工参考414实体分开评价。分词器、容量及更新数不完全相同，不是纯架构消融。')
    follow_path = batch/'delivery/run_context_followup_001/report_app/src/data.json'
    follow = load(follow_path)
    query('context_trials',follow['queries']['rounds']['rows'],[follow_path],
          '两轮内部各比较384和8192窗口；第二轮同时含病例归一、加权及选模调整，不能将跨轮差值归于单一因素。')
    registry = [
        dict(stage='原始双标试验',reference='保留个人标注视图，未经最终裁决',change='中文BERT跨度多任务、全文滑窗',runs='run_001 / run_002',status='历史链路试验，单列参考'),
        dict(stage='AI样例参考',reference='AI样例及未决点屏蔽',change='保持患者划分，更换训练参考',runs='run_003',status='不等于专家金标'),
        dict(stage='基座替换',reference='同一AI样例参考',change='中文BERT → mmBERT-base',runs='run_mmbert_002',status='实体改善，病例分支退步'),
        dict(stage='人工确认与混合监督',reference='182例人工确认＋训练合成数据',change='抽取、属性、分层病例融合与小模型',runs='run_hybrid_002 / run_modular_002',status='当前病例基线'),
        dict(stage='错误驱动组合',reference='同一人工冻结参考',change='学习候选＋原文绑定＋编号约束',runs='run_combined_evidence_001',status='当前实体方案'),
        dict(stage='长上下文试验',reference='同一人工冻结参考',change='384 / 8192配对重训及归一',runs='run_long_context_002 / run_normalized_context_001',status='保留结果，未替换当前组合')]
    query('versions',registry,[ROOT/'documentation/model_training/schema-multitask-trial.md',
          ROOT/'documentation/model_training/mmbert-base-comparison.md',ROOT/'documentation/model_training/error-driven-improvement.md'],
          '版本按核心改动和参考性质登记；不同参考间不连接成效果曲线。')
    history_path = batch/'training/run_hybrid_002/validation_history.jsonl'
    sources[history_path.resolve()] = sha256(history_path)
    history = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    training_rows = [dict(epoch=h['epoch'],loss=h['loss'],selectionScore=h['selection_score'],
        EntityF1Rate=next(iter(h['metrics']['entities']['runs'].values()))['overall']['micro']['f1']) for h in history]
    query('training_curve',training_rows,[history_path],
          '人工确认混合监督run_hybrid_002的实际训练loss、综合验证选模分数及验证实体micro F1；不是当前完整组合的训练曲线。')

    timing_path,speed_path = timing_dir/'annotation_timing.json',speed_dir/'model_speed.json'
    timing,speed = load(timing_path),load(speed_path)
    timing_by_id = {str(r['task_id']):r for r in timing['case_rows']}
    if len(timing_by_id)!=len(timing['case_rows']) or len(speed['rows'])!=len(timing_by_id):
        raise ValueError('Speed/timing coverage mismatch')
    for r in speed['rows']:
        t = timing_by_id[str(r['task_id'])]
        if r['text_sha256']!=t['text_sha256'] or r['characters']!=t['characters']:
            raise ValueError('Speed/timing text hash mismatch')
    speed_points = [dict(sample=f'样本{i+1:03d}',characters=r['characters'],milliseconds=r['milliseconds'])
                    for i,r in enumerate(speed['rows'])]
    query('speed_points',speed_points,[speed_path],
          '182例逐例3次计时的中位数；全文串行、权重常驻且预热，分词至组合后处理，排除加载/磁盘/网络/排队。样本编号为报告内序号。')
    query('speed_groups',speed['length_groups'],[speed_path],
          '字符长度组内逐例中位耗时的P50/P95；≥10000字符只有1例，不代表稳定尾部估计。')
    query('annotation_hist',timing['annotation_time_histogram'],[timing_path],
          '364次有效lead_time记录；记录时间不能识别持续工时、页面离开或预标注使用模式。')
    runtime = [dict(cases=speed['summary']['cases'],repetitions=speed['repetitions'],
        p50_ms=speed['summary']['p50_ms'],p95_ms=speed['summary']['p95_ms'],
        serial_cases_per_second=speed['summary']['serial_cases_per_second'],
        annotation_records=timing['summary']['valid_annotation_times'],
        annotation_median_seconds=timing['summary']['annotation_median_seconds'],
        annotation_p95_minutes=timing['summary']['annotation_p95_seconds']/60)]
    query('runtime',runtime,[speed_path,timing_path,speed_dir/'benchmark_receipt.json'],
          '模型范围与标注记录范围不同，不相除计算节时倍数；速度来源包含训练/验证/开发病例，仅用于性能测量。')

    improvement = overall[-1]['f1']-overall[1]['f1']
    summary = (f'- 同批开发评估中，严格实体micro F1从{pct(overall[1]["f1"])}提高到{pct(overall[-1]["f1"])}，增加{improvement*100:.2f}个百分点；误报113→84、漏报88→64。收益来自学习候选与确定性原文约束的组合。\n'
               f'- 类别均衡改善较小：实体macro F1从{pct(overall[1]["macro_f1"])}到{pct(overall[-1]["macro_f1"])}；32/49类有开发参考。病例分类保留原验证选中模型，macro F1为{pct(selected_case["macro_f1"])}。\n'
               f'- 当前组合对182份全文各测3次，逐例中位耗时的P50为{speed["summary"]["p50_ms"]:.2f}ms、P95为{speed["summary"]["p95_ms"]:.2f}ms；已具备本机离线速度证据，人工节时和持续服务容量仍待实测。\n'
               f'- 报告定位为阶段训练成效。患者组重采样的差值95%区间为[{boot_rows[0]["lower_pp"]:.2f}, {boot_rows[0]["upper_pp"]:.2f}]个百分点，包含0；小样本仍有较大波动。27例已参与开发诊断，人工参考未经独立专家签署，需新真实批次验收。')
    sections = [
      dict(id='scope',title='一、任务与数据基础',queryIds=['splits','label_support'],text=
        '## 一、任务与数据基础\n\n模型从中文电子病历中提取实体、实体属性及关系，并提供待复核的病例类别信号。训练与评价分为四个任务，分别计算成效。\n\n人工审查冻结共182例、11,845个审查点；审查点不等于实体数或独立病例数。当前真实训练/验证/开发评估为128/27/27例，对应73/16/17个患者组，1000条规则合成样本仅进入训练。当前四份冻结文件哈希已复核，患者及精确全文不跨集合；近重复审计仍需补充。\n\n当前开发评估含414个参考实体，覆盖32/49类。图中展示参考实体数最多的12类；完整覆盖表在附录。参考和Schema随批次冻结，未来修订需新版本。'),
      dict(id='versions',title='二、版本演进与比较范围',queryIds=['versions','base_comparison','context_trials'],text=
        '## 二、版本演进与比较范围\n\n模型经历了原始双标试验、AI样例参考、基座替换、人工确认混合监督、错误驱动组合和长上下文对照。参考答案和模型方案同时演进，因此分别登记版本，并在各自固定参考内比较。\n\n历史AI样例基座对照中，中文BERT实体F1为48.73%，mmBERT为69.88%；对应病例macro F1为61.98%和33.48%，说明实体改善不必然带动病例任务。本组只有320个参考实体，不能与当前414实体参考直接连成提升曲线。\n\n长窗试验已实际训练并完成重载。第一轮384/8192实体F1为76.15%/77.58%；病例归一及加权后第二轮为76.44%/76.38%。它们未支持替换当前实体组合。跨轮同时变化多项策略，窗口长度不能作为唯一原因。'),
      dict(id='entities',title='三、实体抽取的整体与分项成效',queryIds=['overall','labels','bootstrap'],text=
        f'## 三、实体抽取的整体与分项成效\n\n固定当前人工参考，正则F1为{pct(overall[0]["f1"])}，纠错前模型为{pct(overall[1]["f1"])}，当前组合为{pct(overall[-1]["f1"])}。当前组合精确率{pct(overall[-1]["precision"])}、召回率{pct(overall[-1]["recall"])}。\n\n候选补全增加召回，也增加误报；原文约束提高精确率，但增加漏报。组合方案在两者之间取得当前最优开发F1。分支比较能说明本轮方案的取舍，但方案设计已受本批错误启发，不作为独立因果证明。\n\nmicro汇总全部实体，macro平均有参考的类别。两者差距说明总体改进仍未充分覆盖弱类别。标签热力图保留无样本空值，逐标签表同时给出TP/FP/FN。\n\n'+
        f'按17个患者组进行2000次配对bootstrap，差值95%经验区间为[{boot_rows[0]["lower_pp"]:.2f}, {boot_rows[0]["upper_pp"]:.2f}]个百分点。它描述本批患者样本波动，不能抵消开发评估复用偏倚；尚未完成多随机种子稳定性对照。'),
      dict(id='errors',title='四、错误减少及改进代价',queryIds=['errors','error_categories','labels'],text=
        '## 四、错误减少及改进代价\n\n误报由113降至84，漏报由88降至64。既有逐项审查显示，纠错前95/113个误报集中于数值或体温，35/88个漏报是时间表达；同一病例贡献96/201个实体错误，说明总体指标受个别复杂病例影响。\n\n时间表达F1改善伴随精确率下降；体温、数值约束也存在新增漏报。编号约束移除了7个参考实体，原参考未修改，疑点单独保留。下面按匹配残差类别比较改进前后，不将实体、属性与病例错误相加成“病例错误总数”。\n\n本报告不嵌入真实病历正文。典型问题以已核查的错误统计及原运行中的内部账本追溯；对外引用真实案例仍需单独完成展示审查。'),
      dict(id='tasks',title='五、属性、关系与病例分类',queryIds=['attributes','detection','relations','cases','case_classes','confusion'],text=
        '## 五、属性、关系与病例分类\n\n属性评分限于有合法已知值的参考槽位；实体未严格命中即计错误。“实体已匹配条件下正确率”另列分母，不与端到端正确率混用，也不当作人工实体输入实验。检验阳性从1/7到7/7，来自3位患者；改善源于同条原文绑定。注意力属性头没有超过验证基线，不能把阳性修复归功于该头训练。\n\n标本类型117处参考中，116处为“原文未说明”，仅1处为具体标本且未命中；病程变化无参考。高总体槽位正确率不能证明多标本、少数属性值能力。完整实体＋全属性记录匹配率尚未计算，不能由槽位均值推算。\n\n关系仅评价152条已知正例的严格召回。没有完整负例参考，精确率和F1保持不可评价。\n\n当前病例分类macro F1为59.00%、准确率70.37%；目标病例与待专业复核各4例，召回均为25%。混淆矩阵展示原始数量及行归一比例。新候选开发分数较高，但验证均未超过当前60.00%，因此保留原模型。新实体纠错尚未自动进入原病例融合特征，病例任务仍需独立改进。'),
      dict(id='usage',title='六、运行速度与标注使用证据',queryIds=['speed_points','speed_groups','annotation_hist','runtime'],text=
        f'## 六、运行速度与标注使用证据\n\n当前组合在RTX 4070 Ti SUPER上，182份全文各随机顺序串行测量3次；逐例中位耗时总体P50={speed["summary"]["p50_ms"]:.2f}ms、P95={speed["summary"]["p95_ms"]:.2f}ms。计时包括分词、全部窗口编码与解码、病例证据融合、候选补全和原文绑定，排除加载、网络、排队和磁盘I/O。≥10000字符只有1例，其P95不是稳定估计。\n\n12份原始导出整合为182例、364次有效标注时间记录。lead_time中位数64.94秒、P95为39.22分钟；保留79次不足10秒及13次至少1小时记录。平台记录不能识别纯人工/辅助模式、页面离开或持续工时。\n\n本轮仅展示推理速度与标注记录分布，不相除计算人工节时倍率。人工修订效率、复核后质量、HTTP持续并发和医院容量尚未完成配对实测。'),
      dict(id='validation',title='七、结果可靠性与验收安排',queryIds=['bootstrap','splits','versions'],text=
        '## 七、结果可靠性与验收安排\n\n本次复算了固定开发集上的五种实体方案、当前属性/关系和四个病例候选，核对已保存报告；复查患者、精确全文及合成数据边界和四份人工冻结文件。实际模型训练和重载状态引用原运行凭据，本次没有重新训练或加载模型。\n\n当前实体组合已实测重建，与保存预测逐例一致；离线重建不能替代Label Studio回写、并发与实际多人操作验收。当前27例已经参与开发，应长期标为开发基准。\n\n后续验收需要：锁定模型、阈值和Schema后，以未参与开发的新真实批次评估；独立专家核查参考并增加目标/复核病例及低频实体、阳性、标本、方式和完整关系参考；按来源、年龄和文本长度分层报告；开展患者分组、多种子及近重复检查。当前不报告尚无可靠字段支持的跨医院或成人/儿童分层结果。'),
      dict(id='next',title='八、下一步及技术附录',queryIds=['training_curve','labels','label_support'],text=
        '## 八、下一步及技术附录\n\n1. 保留固定开发基准，另建未参与开发的新真实验收批次；优先补少数类别与关键属性。\n2. 以按患者完整折外的纠错实体特征训练病例融合，通过验证决定是否替换；不以开发最高值选择。\n3. 对真实少数类、合成来源和任务头做单项对照，记录新增错误及失败方案。\n4. 随机或交叉分配可比任务，记录纯人工与预标注修订的耗时，并独立复核质量；另测HTTP持续负载与失败。\n\n下列曲线来自run_hybrid_002的实际混合监督训练，仅解释该运行的收敛与验证变化。loss下降不直接证明泛化；综合选模分数不是单一F1。完整49类评分与真实集合覆盖表便于后续更新。负责人、日期和验收阈值待实际安排，不作推定承诺。')]
    snapshot = dict(surface='report',title='实体抽取已改善，病例分类与独立验收仍需推进',status='observed',
                    generatedAt=datetime.now(timezone.utc).isoformat(),buildStatus='creating',filters=[],
                    report=dict(asOf='2026-10-12',summary=summary,sections=sections),queries=queries)
    write_json(out/'reviewed_snapshot.json',snapshot)
    write_json(out/'calculation_checks.json',dict(entity_recomputed=True,case_recomputed=True,attribute_relation_recomputed=True,
        saved_counts_agree=True,patient_and_exact_text_disjoint=True,synthetic_training_only=True,
        frozen_files_unchanged=frozen_checks,timing_speed_text_hash_join=True,bootstrap=bootstrap,
        not_performed=['New training/model loading','Independent medical acceptance','Near-duplicate audit','Human assistance efficiency trial','Continuous HTTP load']))
    def markdown_table(rows,columns):
        lines=['| '+' | '.join(caption for _,caption in columns)+' |','| '+' | '.join('---' for _ in columns)+' |']
        for row in rows:
            values=[]
            for field,_ in columns:
                value=row.get(field)
                if value is None:value='—'
                elif isinstance(value,float):value=pct(value) if field in ['f1','precision','recall','macro_f1','before_f1','after_f1','entity_f1','case_macro_f1','validation_f1','recall'] else f'{value:.2f}'
                values.append(str(value).replace('|','/'))
            lines.append('| '+' | '.join(values)+' |')
        return '\n'.join(lines)
    tables_for_sections = {'scope':[('splits',[('split','集合'),('real_cases','真实病例'),('synthetic_cases','合成病例'),('patient_groups','真实患者组')])],
      'versions':[('versions',[('stage','阶段'),('reference','参考'),('change','核心变化'),('runs','运行'),('status','状态')]),('base_comparison',[('model','历史基座'),('entity_f1','实体F1'),('case_macro_f1','病例macro F1')])],
      'entities':[('overall',[('version','方案'),('precision','P'),('recall','R'),('f1','micro F1'),('macro_f1','macro F1'),('tp','TP'),('fp','FP'),('fn','FN')])],
      'errors':[('error_categories',[('category','错误类型'),('before','改进前'),('after','改进后')])],
      'tasks':[('cases',[('model','病例方案'),('validation_f1','验证macro F1'),('macro_f1','开发macro F1'),('selected','当前采用')]),('attributes',[('attribute','属性'),('support','参考槽位'),('before','改进前正确'),('after','改进后正确')]),('relations',[('version','关系方案'),('known_positive_support','已知正例'),('strict_hits','严格命中'),('recall','召回')])],
      'usage':[('speed_groups',[('label','字符长度'),('cases','病例数'),('median_ms','P50(ms)'),('p95_ms','P95(ms)')])],
      'next':[('labels',[('label','标签'),('support','参考数'),('before_f1','前F1'),('after_f1','后F1'),('delta_pp','变化百分点'),('tp','TP'),('fp','FP'),('fn','FN')])]}
    body = '# 模型训练成效报告\n\n证据截止：2026-10-12。阶段结果，供审阅。\n\n## 核心结论\n\n'+summary+'\n\n'
    for section in sections:
        body+=section['text']+'\n\n'
        for key,columns in tables_for_sections.get(section['id'],[]):
            body+=markdown_table(queries[key]['rows'],columns)+'\n\n'
    body+='## 证据与复现\n\n全部输入哈希、代码版本及实际检查范围见同目录report_manifest.json和calculation_checks.json。图表、逐类搜索和来源查看见report_app网页。报告未包含病历正文、患者标识或标注人身份。\n'
    (out/'report.md').write_text(body,encoding='utf-8')
    write_json(out/'report_manifest.json',dict(stage='delivery',run_id=out.name,batch_id=batch.name,
        created_at=snapshot['generatedAt'],source_files=[dict(path=str(p),sha256=h) for p,h in sorted(sources.items())],
        schema_sha256=sha256(schema_path),parameters=dict(bootstrap_iterations=2000,bootstrap_seed=42,raw_medical_text_embedded=False),
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        working_tree=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
        code_sha256=sha256(Path(__file__)),outputs={p.name:sha256(p) for p in out.iterdir() if p.is_file()},
        verification='Offline scores and reference boundaries recomputed; UI check recorded separately.'))
    print(json.dumps(dict(output=str(out.resolve()),queries=len(queries),rows=sum(len(q['rows']) for q in queries.values()),
                          entity_f1=overall[-1]['f1'],case_f1=selected_case['macro_f1']),ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['batch-dir','timing-dir','speed-dir','output-dir']:
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    build(args.batch_dir,args.timing_dir,args.speed_dir,args.output_dir)


if __name__=='__main__':
    main()
