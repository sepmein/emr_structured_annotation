import React from 'react';
import {DataComponent,DataTable,EvidenceChart,ReportSection,RichNarrative,useDataApp} from '../../data-app-public.jsx';

const pct=v=>v==null?'—':`${(v*100).toFixed(2)}%`;
const num=v=>v==null?'—':typeof v==='number'?Number.isInteger(v)?v:v.toFixed(2):v;
const fieldName=v=>({finding_context:'存在状态',temporality:'时间属性',clinical_course:'病程变化',conditional:'条件',hypothetical:'假设',experiencer:'主体',test_result:'检验结果',specimen_type:'标本类型',detection_method:'检测方式'})[v]||v;
const optionName=v=>({positive:'阳性',negative:'阴性',unknown:'无法判断'})[v]||v;
const col=(field,label,renderCell)=>({field,label,...(renderCell?{renderCell}:{}),...(renderCell===pct||renderCell===num?{align:'right'}:{})});
const definitions={
 entities:['严格实体F1：原权重与配对重训',[col('model','分支'),col('validation_f1','验证F1',pct),col('f1','开发F1',pct),col('precision','精确率',pct),col('recall','召回率',pct),col('fp','误报',num),col('fn','漏报',num),col('status','状态')],'entity-table'],
 cases:['病例四分类：两边分别训练同一架构',[col('model','抽取器'),col('branch','验证所选分支'),col('validation_f1','验证macro F1',pct),col('macro_f1','开发macro F1',pct),col('accuracy','开发准确率',pct)],'case-table'],
 direct_cases:['直接病例头：探索结果，不按开发分数改选',[col('model','窗口方案'),col('validation_f1','验证macro F1',pct),col('macro_f1','开发macro F1',pct),col('accuracy','开发准确率',pct),col('status','选用状态')],'direct-case-table'],
 groups:['长短病例：实体效果分开核对',[col('group','长度组'),col('model','分支'),col('cases','病例数',num),col('support','参考实体',num),col('f1','严格F1',pct),col('fp','误报',num),col('fn','漏报',num)],'group-table'],
 lengths:['全文窗口数与实体监督覆盖',[col('split','集合'),col('window','窗口token',num),col('real_cases','真实病例',num),col('synthetic_cases','合成病例',num),col('max_tokens','真实最长token',num),col('windows','全部窗口',num),col('entities','参考实体',num),col('covered','可表示实体',num)],'length-table'],
 runtime:['实际8192 token训练预检',[col('tokens','完整窗口',num),col('batch_size','每步窗口数',num),col('peak_gib','峰值GiB',num),col('backward_finite','反向梯度有限',v=>v?'通过':'未通过'),col('same_span_outputs','跨度输出一致',v=>v?'通过':'未通过')],'runtime-table'],
 exposure:['真实与合成的名义监督权重',[col('window','窗口token',num),col('basis','计权方式'),col('nominal_real_weight','名义真实权重',num),col('nominal_synthetic_weight','名义合成权重',num),col('nominal_synthetic_weight_fraction','名义合成占比',pct)],'exposure-table'],
 baseline:['现有组合流程继续保留',[col('model','流程'),col('entity_f1','实体F1',pct),col('case_f1','病例macro F1',pct)],'baseline-table'],
 rounds:['两轮训练策略的完整对照',[col('round','轮次'),col('window','窗口'),col('validation_entity_f1','实体验证F1',pct),col('entity_f1','实体开发F1',pct),col('validation_case_f1','病例验证F1',pct),col('case_f1','融合开发F1',pct),col('direct_case_f1','附带直接头开发F1',pct)],'round-table'],
 pooling:['8K冻结编码器：首token与全文平均表示',[col('pool','表示',v=>({cls:'首token',mean:'全文平均',cls_cues:'首token＋线索',mean_cues:'全文平均＋线索'})[v]||v),col('C','正则参数',num),col('oof','患者三折F1',pct),col('validation_f1','验证F1',pct),col('test_f1','开发F1',pct),col('selected','所选',v=>v?'是':'否')],'pool-table'],
 latency:['27例逐病例本地推理时间',[col('model','分支'),col('total_seconds','总秒数',num),col('p50_ms','P50毫秒',num),col('p95_ms','P95毫秒',num),col('windows','窗口数',num)],'latency-table'],
 attributes:['9属性：已知参考槽位正确率',[col('field','属性',fieldName),col('model','分支'),col('support','参考槽位',num),col('correct','正确',num),col('accuracy','正确率',pct)],'attribute-table'],
 detection:['病原体检测属性：逐选项结果',[col('field','字段',fieldName),col('option','参考选项',optionName),col('model','分支'),col('support','已知参考',num),col('correct','正确',num),col('recall','逐值召回',pct)],'detection-table'],
 paired:['逐病例变化：8192与384',[col('task_id','病例'),col('reference','人工参考'),col('before','384类别'),col('after','8192类别'),col('before_errors','384实体错误',num),col('after_errors','8192实体错误',num),col('entity_error_change','错误变化',num)],'paired-table']
};
const previews={'https://huggingface.co/jhu-clsp/mmBERT-base':{title:'官方mmBERT-base模型卡',summary:'声明22层、768维、307M参数和8192最大序列长度；本地max_position_embeddings也是8192。本项目训练效果由单独实测决定。',approvedForReport:true}};

export function ReportContent(){
 const {snapshot,reviewedPeriodRows,visible,canEdit,mode,appTitle,setAppTitle}=useDataApp();
 const rows=k=>reviewedPeriodRows(k);
 const table=k=>{const [title,columns,id]=definitions[k];return visible(id)&&<DataComponent id={id} queryId={k} kind="table" title={title} sourceRows={rows(k)} displayRows={rows(k)}><DataTable rows={rows(k)} columns={columns} label={title} searchable={['detection','attributes','paired','pooling'].includes(k)}/></DataComponent>};
 const summaryQueries=['entities','cases','direct_cases','groups','rounds','pooling','baseline'];
 return <article className="report-content long-context-report">
  <header className="report-hero"><h1 data-data-app-title contentEditable={canEdit&&mode==='edit'} suppressContentEditableWarning onBlur={canEdit&&mode==='edit'?e=>setAppTitle(e.currentTarget.textContent.trim()||appTitle):undefined}>{appTitle}</h1></header>
  {visible('summary')&&<ReportSection id="summary" title="对照结论" queryId="entities" queryIds={summaryQueries} sourceRowsByQuery={Object.fromEntries(summaryQueries.map(k=>[k,rows(k)]))} showHeading={false}><RichNarrative id="summary:body" value={'## 对照结论\n\n'+snapshot.report.summary}/></ReportSection>}
  {snapshot.report.sections.map(s=><React.Fragment key={s.id}>
   {visible(s.id)&&<ReportSection id={s.id} title={s.title} queryId={s.queryIds[0]} queryIds={s.queryIds} sourceRowsByQuery={Object.fromEntries(s.queryIds.map(k=>[k,rows(k)]))} showHeading={false}><RichNarrative id={s.id+':body'} value={s.text} sourcePreviews={previews}/></ReportSection>}
   {s.id==='tools'&&<>{table('runtime')}{rows('exposure').length>0&&table('exposure')}</>}
   {s.id==='annotation'&&table('lengths')}
   {s.id==='next'&&table('baseline')}
   {s.id==='results'&&<>
    {visible('entity-chart')&&rows('entities').some(r=>r.f1!=null)&&<EvidenceChart id="entity-chart" queryId="entities" title="原权重、推理放宽与本轮配对重训的实体F1" spec={{type:'bar',x:'short',y:'EntityF1Rate',stackable:false,valueDecimals:2}} rows={rows('entities').map(r=>({...r,EntityF1Rate:r.f1}))} sourceRows={rows('entities')} height={340}/>}
    {table('entities')}
    {visible('case-chart')&&rows('cases').some(r=>r.macro_f1!=null)&&<EvidenceChart id="case-chart" queryId="cases" title="病例分类：按验证选择的两组模型" spec={{type:'bar',x:'model',y:'CaseF1Rate',stackable:false,valueDecimals:2}} rows={rows('cases').map(r=>({...r,CaseF1Rate:r.macro_f1}))} sourceRows={rows('cases')} height={320}/>}
    {table('cases')}{table('direct_cases')}{table('groups')}{table('attributes')}{table('detection')}{table('latency')}{table('paired')}
    {rows('rounds').length>0&&table('rounds')}{rows('pooling').length>0&&table('pooling')}
   </>}
  </React.Fragment>)}
 </article>;
}
