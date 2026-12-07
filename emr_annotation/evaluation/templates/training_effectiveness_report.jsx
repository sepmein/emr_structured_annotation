import React, {useState} from 'react';
import {DataComponent, DataTable, Dropdown, EvidenceChart, ReportSection, RichNarrative, useDataApp} from '../../data-app-public.jsx';

const pct=v=>v==null?'不可评价':`${(v*100).toFixed(2)}%`;
const number=v=>v==null?'—':typeof v==='number'&&!Number.isInteger(v)?v.toFixed(2):String(v);
const col=(field,label,format)=>({field,label,...(format?{renderCell:format,align:'right'}:{})});
const columns={
 splits:[col('split','集合'),col('real_cases','真实病例',number),col('synthetic_cases','合成病例',number),col('patient_groups','患者组',number)],
 versions:[col('stage','阶段'),col('reference','参考性质'),col('change','核心变化'),col('runs','运行'),col('status','结果与采用状态')],
 overall:[col('version','方案'),col('precision','P',pct),col('recall','R',pct),col('f1','micro F1',pct),col('macro_f1','macro F1',pct),col('tp','TP',number),col('fp','FP',number),col('fn','FN',number)],
 base_comparison:[col('model','历史基座'),col('entity_support','参考实体',number),col('entity_f1','实体F1',pct),col('case_macro_f1','病例macro F1',pct)],
 context_trials:[col('round','试验轮次'),col('window','窗口'),col('entity_f1','开发实体F1',pct),col('validation_entity_f1','验证实体F1',pct),col('case_f1','开发病例F1',pct),col('validation_case_f1','验证病例F1',pct)],
 labels:[col('label','实体类别'),col('support','参考数',number),col('regex_f1','正则F1',pct),col('before_f1','纠错前F1',pct),col('after_f1','组合F1',pct),col('delta_pp','变化(百分点)',number),col('tp','TP',number),col('fp','FP',number),col('fn','FN',number)],
 label_support:[col('label','实体类别'),col('train','真实训练实体',number),col('validation','验证实体',number),col('development','开发实体',number)],
 bootstrap:[col('patient_groups','患者组',number),col('iterations','重采样次数',number),col('delta_pp','差值(百分点)',number),col('lower_pp','95%区间下界',number),col('upper_pp','95%区间上界',number)],
 error_categories:[col('category','严格实体错误类型'),col('before','纠错前',number),col('after','组合后',number)],
 attributes:[col('attribute','属性'),col('support','已知参考',number),col('beforeRate','前端到端正确率',pct),col('afterRate','后端到端正确率',pct),col('matched_entity_support','已匹配实体槽位',number),col('conditionalRate','已匹配条件正确率',pct),col('upstream_errors','实体未匹配',number),col('matched_errors','已匹配属性错',number)],
 detection:[col('field','字段'),col('option','参考值'),col('support','参考数',number),col('before','前命中',number),col('after','后命中',number),col('afterRate','后召回',pct)],
 relations:[col('version','方案'),col('known_positive_support','已知正例',number),col('strict_hits','严格命中',number),col('recall','正例召回',pct)],
 cases:[col('model','病例分类器'),col('validation_f1','验证macro F1',pct),col('oof_f1','患者3折OOF',pct),col('macro_f1','开发macro F1',pct),col('accuracy','开发准确率',pct),col('selected','当前采用',v=>v?'是':'否')],
 case_classes:[col('label','病例类别'),col('support','参考数',number),col('tp','命中',number),col('precision','精确率',pct),col('recall','召回率',pct),col('f1','F1',pct)],
 speed_groups:[col('label','字符长度'),col('cases','病例数',number),col('median_ms','P50(ms)',number),col('p95_ms','P95(ms)',number)]
};
const colors={before:'#687b8b',after:'#246a92',beforeRate:'#687b8b',afterRate:'#246a92',PrecisionRate:'#718595',RecallRate:'#bb8331',F1Rate:'#246a92',median_ms:'#246a92',p95_ms:'#bb8331'};

export function ReportContent(){
 const {snapshot,reviewedPeriodRows,visible,canEdit,mode,appTitle,setAppTitle}=useDataApp();
 const [labelView,setLabelView]=useState('重点12类');
 const [matrixMeasure,setMatrixMeasure]=useState('数量');
 const rows=key=>reviewedPeriodRows(key);
 const table=(key,title,searchable=false)=>visible(key+'-table')&&<DataComponent id={key+'-table'} queryId={key} kind="table" title={title} sourceRows={rows(key)} displayRows={rows(key)}><DataTable rows={rows(key)} columns={columns[key]} label={title} searchable={searchable}/></DataComponent>;
 const chart=(id,key,title,spec,display=rows(key),height=340,extra={})=>visible(id)&&<EvidenceChart id={id} queryId={key} title={title} spec={{stackable:false,valueDecimals:2,...spec}} rows={display} sourceRows={rows(key)} height={height} {...extra}/>;
 const labelSet=new Set((labelView==='全部49类'?rows('labels'):labelView==='有参考32类'?rows('labels').filter(r=>r.support):rows('labels').slice(0,12)).map(r=>r.label));
 const heatRows=rows('label_heatmap').filter(r=>labelSet.has(r.label));
 const narrative=section=>visible(section.id)&&<ReportSection id={section.id} title={section.title} queryId={section.queryIds[0]} queryIds={section.queryIds} sourceRowsByQuery={Object.fromEntries(section.queryIds.map(k=>[k,rows(k)]))} showHeading={false}><RichNarrative id={section.id+':body'} value={section.text}/></ReportSection>;
 return <article className="report-content effectiveness-report">
  <header className="report-hero"><h1 data-data-app-title contentEditable={canEdit&&mode==='edit'} suppressContentEditableWarning onBlur={canEdit&&mode==='edit'?e=>setAppTitle(e.currentTarget.textContent.trim()||appTitle):undefined}>{appTitle}</h1></header>
  {visible('summary')&&<ReportSection id="summary" title="核心结论" queryId="overall" queryIds={['overall','cases','runtime','bootstrap']} sourceRowsByQuery={Object.fromEntries(['overall','cases','runtime','bootstrap'].map(k=>[k,rows(k)]))} showHeading={false}><RichNarrative id="summary:body" value={'## 核心结论\n\n'+snapshot.report.summary}/></ReportSection>}
  {snapshot.report.sections.map(s=><React.Fragment key={s.id}>
   {narrative(s)}
   {s.id==='scope'&&<>
    {table('splits','真实病例、合成训练数据与患者组')}
    {chart('label-support-chart','label_support','开发参考中实体数最多的12类',{type:'horizontalBar',x:'label',y:'development',yLabel:'参考实体数'},[...rows('label_support')].sort((a,b)=>b.development-a.development).slice(0,12),490)}
   </>}
   {s.id==='versions'&&<>{table('versions','各阶段核心改动与参考性质')}{table('base_comparison','历史AI样例参考：基座配对结果')}{table('context_trials','人工参考：两轮窗口配对试验')}</>}
   {s.id==='entities'&&<>
    {chart('entity-chart','overall','同一人工参考上的实体精确率、召回率与F1',{type:'bar',x:'version_label',y:'F1Rate',fields:['PrecisionRate','RecallRate','F1Rate'],colors,legend:{labels:{PrecisionRate:'精确率',RecallRate:'召回率',F1Rate:'micro F1'}},xTickLabelLayout:'wrapped'},rows('overall').map(r=>({...r,version_label:{regex:'正则',baseline:'基线',candidate:'候选',constraint:'约束',combined:'组合'}[r.version_id],PrecisionRate:r.precision,RecallRate:r.recall,F1Rate:r.f1})),410)}
    {table('overall','五种方案的严格评分与原始计数')}
    {visible('labels-heatmap')&&<EvidenceChart id="labels-heatmap" queryId="label_heatmap" title="实体类别F1" spec={{type:'heatmap',x:'version',y:'F1Rate',series:'label',colorDomain:[0,1],showValues:true,missingValues:'gap',tooltipFields:[{field:'support',label:'参考实体数'}]}} rows={heatRows} sourceRows={heatRows} height={Math.max(430,labelSet.size*31+110)} headerControls={<Dropdown label="实体范围" showLabel value={labelView} choices={['重点12类','有参考32类','全部49类']} onChange={setLabelView}/>}/>}
    <RichNarrative id="heatmap-note" value="灰色的—表示该类没有参考实体，不能当作0分或已验证能力；各范围的原始分母可在来源中查看。"/>
    {table('bootstrap','患者组重采样：本批差值区间包含0')}
   </>}
   {s.id==='errors'&&<>
    {chart('error-chart','errors','误报与漏报均减少',{type:'bar',x:'error',y:'before',fields:['before','after'],colors,legend:{labels:{before:'纠错前',after:'组合后'}}},rows('errors'),330)}
    {chart('category-chart','error_categories','按实体匹配残差拆解错误变化',{type:'horizontalBar',x:'category',y:'before',fields:['before','after'],colors,legend:{labels:{before:'纠错前',after:'组合后'}}},rows('error_categories'),Math.max(360,rows('error_categories').length*58))}
    {table('error_categories','错误归类计数，可与FP/FN核对')}
   </>}
   {s.id==='tasks'&&<>
    {chart('attribute-chart','attributes','9属性：已知参考槽位端到端正确率',{type:'horizontalBar',x:'attribute',y:'beforeRate',fields:['beforeRate','afterRate'],colors,legend:{labels:{beforeRate:'纠错前',afterRate:'组合后'}}},rows('attributes'),480)}
    {table('attributes','属性分母、条件正确率及上游错误')}
    {chart('detection-chart','detection','检验结果各值的召回；阳性只有7处',{type:'bar',x:'option',y:'beforeRate',fields:['beforeRate','afterRate'],colors,legend:{labels:{beforeRate:'纠错前',afterRate:'组合后'}}},rows('detection').filter(r=>r.field==='检验结果'),340)}
    {table('detection','检验结果、具体标本与检测方式逐值附表',true)}
    {table('relations','关系：仅已知正例召回，完整P/F1不可评价')}
    {chart('case-chart','cases','病例分类：验证与开发结果分别展示',{type:'horizontalBar',x:'model',y:'validationRate',fields:['validationRate','developmentRate'],colors:{validationRate:'#687b8b',developmentRate:'#246a92'},legend:{labels:{validationRate:'验证macro F1',developmentRate:'开发macro F1'}}},rows('cases').map(r=>({...r,validationRate:r.validation_f1,developmentRate:r.macro_f1})),440)}
    {table('cases','病例候选与当前保留方案')}
    {visible('confusion-chart')&&<EvidenceChart id="confusion-chart" queryId="confusion" title={matrixMeasure==='数量'?'病例混淆：数量':'病例混淆：比例'} spec={{type:'heatmap',x:'prediction_label',y:matrixMeasure==='数量'?'count':'RecallRate',series:'reference_label',showValues:true,reverseRows:true,...(matrixMeasure==='比例'?{colorDomain:[0,1]}:{}),tooltipFields:[{field:'count',label:'病例数'},{field:'reference',label:'完整真实类别'},{field:'prediction',label:'完整预测类别'}]}} rows={rows('confusion').map(r=>({...r,reference_label:{目标病例信号:'目标信号',待专业复核:'待复核'}[r.reference]||r.reference,prediction_label:{目标病例信号:'目标信号',待专业复核:'待复核'}[r.prediction]||r.prediction}))} sourceRows={rows('confusion')} height={380} headerControls={<Dropdown label="显示" showLabel value={matrixMeasure} choices={['数量','比例']} onChange={setMatrixMeasure}/>}/>}
    <RichNarrative id="confusion-note" value="行是真实类别，列是预测类别；目标信号指目标病例信号，待复核指待专业复核。比例按每个真实类别的病例数归一。"/>
    {table('case_classes','当前病例模型逐类效果与参考数')}
   </>}
   {s.id==='usage'&&<>
    {chart('speed-chart','speed_points','全文字符长度与当前组合推理耗时',{type:'scatter',x:'characters',y:'milliseconds',xLabel:'原文字符数',yLabel:'逐例3次中位耗时(ms)'},rows('speed_points'),400)}
    {chart('speed-groups-chart','speed_groups','长度分组的P50与P95；最长组只有1例',{type:'bar',x:'label',y:'median_ms',fields:['median_ms','p95_ms'],colors,legend:{labels:{median_ms:'P50(ms)',p95_ms:'P95(ms)'}},xTickLabelLayout:'wrapped'},rows('speed_groups'),360)}
    {table('speed_groups','全文速度与各长度组病例数')}
    {chart('annotation-chart','annotation_hist','364次平台标注记录耗时，保留长尾',{type:'bar',x:'label',y:'count',xTickLabelLayout:'wrapped'},rows('annotation_hist'),350)}
   </>}
   {s.id==='next'&&<>
    {chart('training-loss-chart','training_curve','混合监督run_hybrid_002：实际训练loss',{type:'line',x:'epoch',y:'loss',xLabel:'训练轮次',yLabel:'训练loss'},rows('training_curve'),320)}
    {chart('validation-chart','training_curve','同一运行的验证实体F1',{type:'line',x:'epoch',y:'EntityF1Rate',xLabel:'训练轮次'},rows('training_curve'),320)}
    {table('labels','附录：49类严格实体评分',true)}
    {table('label_support','附录：49类真实集合参考数量',true)}
   </>}
  </React.Fragment>)}
 </article>;
}
