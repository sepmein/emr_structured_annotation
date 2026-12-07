/** Build one 25-slide visit report from an aggregate-only evidence bundle.
 * Copy this entry to a private build directory linked to bundled node_modules.
 * No model is loaded, no network request is made, and no source data is changed.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {Presentation,PresentationFile,FileBlob} from '@oai/artifact-tool';

const args={};
for(let i=2;i<process.argv.length;i+=2)args[process.argv[i].replace(/^--/,'')]=process.argv[i+1];
for(const k of ['bundle','workspace','skill-dir','runtime-python'])if(!args[k])throw Error('Missing --'+k);
const d=JSON.parse(await fs.readFile(args.bundle,'utf8'));
if(d.total_slides!==25||d.freeze.cases!==182)throw Error('Unexpected evidence contract');
const workspace=path.resolve(args.workspace),build=path.join(workspace,'.codex_build');
const utils=await import(pathToFileURL(path.join(args['skill-dir'],'container_tools/artifact_tool_utils.mjs')).href);
const font=utils.resolvePresentationFont({fontFamily:'Microsoft YaHei'});
const fontPolicy={basis:'design',families:[font]};
const C={navy:'#143449',blue:'#176B92',teal:'#15948C',amber:'#BC721C',muted:'#657884',grid:'#DCE5EA',light:'#F3F7F9'};
const p=Presentation.create({slideSize:{width:1280,height:720}}),plan=[];
const chartOwners=[],tableOwners=[];
const pct=(v,n=2)=>v==null?'—':(100*v).toFixed(n)+'%';
const num=v=>v.toLocaleString('en-US');
const micro=name=>d.entity_comparison.runs[name].overall.micro;
const digest=async file=>createHash('sha256').update(await fs.readFile(file)).digest('hex');

function text(s,name,value,x,y,w,h,size=28,color=C.navy,bold=false,alignment='left'){
  const sh=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  sh.text=String(value);sh.text.style={typeface:font,fontSize:size,color,bold,alignment,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:0};return sh;
}
function page(title,section,note,sourceKeys=[]){
  const s=p.slides.add();s.background.fill='#FFFFFF';const n=plan.length+1;
  plan.push({slide:n,title,section,sources:sourceKeys.map(k=>d.sources[k]),planned_seconds:d.planned_seconds_main[n-1]??0});
  text(s,'section',section,72,30,1136,32,20,C.teal,true);
  text(s,'title',title,72,81,1136,105,44,C.navy,true);
  text(s,'footer','上海市疾病预防控制中心',72,694,1000,25,16,C.muted);
  text(s,'page',String(n).padStart(2,'0'),1160,694,48,25,16,C.muted,false,'right');
  s.speakerNotes.text=note+'\n\n资料来源：\n'+sourceKeys.map(k=>d.sources[k]).join('\n');return s;
}
function note(s,value,y=635){text(s,'visible-scope',value,72,y,1136,42,20,C.muted);}
function table(s,name,values,{x=72,y=205,w=1136,h=390,cols,body=23,header=22,compact=false}={}){
  const t=s.tables.add({name,rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnTracks:(cols??values[0].map(()=>1)).map(value=>({mode:'fr',value})),values});
  t.borders.assign({fill:C.grid,width:1});
  if(compact)t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({margins:{left:8,right:8,top:0,bottom:0}});
  for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
    const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2?'#FFFFFF':C.light);
    cell.text.style={typeface:font,fontSize:r===0?header:body,color:r===0?'#FFFFFF':C.navy,bold:r===0,verticalAlignment:'middle',alignment:c===0?'left':'center'};
  }
  tableOwners.push(plan.length);return t;
}
function chart(s,name,categories,series,{x=72,y=210,w=780,h=370,max=1,percent=false,legend=false,direction='column',labels=true,axisSize=22}={}){
  const ch=s.charts.add('bar',{name,position:{left:x,top:y,width:w,height:h},categories,series:series.map(r=>({...r,values:r.values.map(v=>v==null?null:Number(v.toPrecision(15)))})),
    hasLegend:legend,legend:{position:'bottom',textStyle:{fontSize:21,fill:C.navy}},
    barOptions:{direction,grouping:'clustered',gapWidth:100},chartFill:'none',plotAreaFill:'none',chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0},
    xAxis:{textStyle:{fontSize:axisSize,fill:C.navy},line:{fill:C.grid,width:1},majorGridlines:null},
    yAxis:{min:0,max,numberFormatCode:percent?'0%':'0',textStyle:{fontSize:20,fill:C.muted},line:{fill:'none',width:0},majorGridlines:{fill:C.grid,width:1}},
    dataLabels:{showValue:labels,position:'outEnd',numberFormatCode:percent?'0.0%':'0',textStyle:{fontSize:24,fill:C.navy,bold:true}}});
  utils.applyPresentationChartFont(ch,{fontFamily:font});chartOwners.push(plan.length);return ch;
}
function rows(s,items,{x=72,y=214,labelWidth=280,rowH=96,size=29}={}){
  items.forEach((r,i)=>{text(s,'label-'+i,r[0],x,y+i*rowH,labelWidth,rowH-12,size,C.blue,true);text(s,'detail-'+i,r[1],x+labelWidth+25,y+i*rowH+2,1136-labelWidth-25,rowH-12,size-2,C.navy);});
}
function node(s,name,label,x,y,w=210,h=85,{size=25,fill=C.light,color=C.navy}={}){
  const sh=s.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'#B9D0DC',width:1}});
  sh.text=label;sh.text.style={typeface:font,fontSize:size,bold:true,color,alignment:'center',verticalAlignment:'middle',insets:6,wrap:'square'};return sh;
}
function connect(s,a,b,fromSide='right',toSide='left',color=C.blue){s.shapes.connect(a,b,{kind:'elbow',fromSide,toSide,line:{fill:color,width:2},tail:{type:'arrow',width:'med',length:'med'}});}
function scatter(s,name,rows,{x=72,y=250,w=550,h=300,xValue,yValue,color=C.blue,xMin=0,yMin=0}={}){
 const ch=s.charts.add('scatter',{name,position:{left:x,top:y,width:w,height:h},series:[{name:'病例观测',xValues:rows.map(xValue).map(v=>Number(v.toPrecision(15))),values:rows.map(yValue).map(v=>Number(v.toPrecision(15))),marker:{symbol:'circle',size:6,fill:color},line:{fill:'none',width:0}}],hasLegend:false,scatterOptions:{style:'marker'},chartFill:'none',plotAreaFill:'none',chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0},xAxis:{min:xMin,textStyle:{fontSize:19,fill:C.muted},numberFormatCode:'0.0',line:{fill:C.grid,width:1}},yAxis:{min:yMin,textStyle:{fontSize:19,fill:C.muted},numberFormatCode:'0.0',majorGridlines:{fill:C.grid,width:1}}});
 utils.applyPresentationChartFont(ch,{fontFamily:font});chartOwners.push(plan.length);return ch;
}
async function image(s,file,alt,x,y,w,h,crop){const bytes=await fs.readFile(file);s.images.add({blob:new Uint8Array(bytes),contentType:'image/png',alt,fit:'contain',position:{left:x,top:y,width:w,height:h},...(crop?{crop}:{})});}

// 1. Cover; a conceptual asset is shown once and identified in speaker notes.
{
  const s=p.slides.add();s.background.fill='#FAFBF8';plan.push({slide:1,title:'风险人群识别高质量数据集建设进展',section:'封面',sources:[d.sources.background],planned_seconds:15});
  await image(s,d.assets.cover,'AI生成的结构化医疗文书概念插画',0,0,1280,720);
  text(s,'cover-context','传染病监测预警高质量数据集',74,108,865,45,30,C.teal,true);
  text(s,'cover-title','风险人群识别\n高质量数据集建设进展',74,201,880,185,58,C.navy,true);
  text(s,'cover-subtitle','标注规范、模型建设与初步结果',77,440,895,53,32,C.blue);
  text(s,'cover-unit','上海市疾病预防控制中心',77,566,860,43,27,C.navy);
  text(s,'cover-date','2026年10月14日',77,626,800,42,26,C.navy);
  s.speakerNotes.text='本次汇报聚焦风险人群识别、标注与模型成果，以肺炎相关公共卫生线索为切入点。整体目标是风险人群影响评估高质量数据集建设，本轮不展开量化风险评估。结果截止2026年10月12日，属于阶段性开发验证。封面为既有AI生成概念插画，非实际病历或培训现场。\n来源：'+d.sources.background;
}
// 2–5. The four core pages requested by the project lead.
{
 const s=page('项目背景、业务任务与建设路径','建设思路','4月国家版方案围绕监测预警需求建设风险人群影响评估子集，包含风险人群识别和风险评估。本次重点汇报识别、标注与模型成果，以肺炎相关公共卫生线索为切入点。表格区分当前识别任务与总体规划，流程说明已建设工具与人工参考如何衔接；流程图不代表所有环节已经在线自动接通。',['background','background_pages','schema','pipeline_verification']);
 text(s,'background-goal','面向监测预警需求，建设风险人群影响评估高质量数据集',72,189,1136,58,31,C.blue,true);
 table(s,'business-task-matrix',[['建设层次','数据与处理任务','成果定位'],['本轮：风险人群识别','病历原文→结构化证据→病例判别','可回溯的病例线索与人工复核依据'],['总体规划：影响评估','结合监测业务建设后续评估数据','背景交代整体目标，本次聚焦识别']],{y:267,h:204,cols:[1.2,1.8,1.8],body:25,header:25,compact:true});
 const stages=[['数据整理','原文合并与导入'],['指南与Schema','统一标注合同'],['双标与核查','可追溯人工参考'],['训练与评价','评分与错误定位'],['复核与迭代','线索复核与迭代']];
 const nodes=stages.map((r,i)=>node(s,'construction-'+i,r.join('\n'),72+i*234,527,200,87,{size:23}));
 nodes.slice(1).forEach((n,i)=>connect(s,nodes[i],n));
 note(s,'本轮建设已形成规范、配套工具、人工参考、实体与病例模型，以及可追溯运行证据',650);
}
{
 const a=d.architecture_details;
 const s=page('模型内部结构与训练开发链路','模型建设','上部是已保存组合实体方案：完整原文按384 token窗口、96重叠滑窗，mmBERT编码后以起止位置低秩打分产生49类候选，最大跨度48、秩32。候选实体表示使用起点、终点、跨度均值与32维标签嵌入，投影为256维，再用于字符边界修正、9个作用域属性分类头和5类关系加无边的MLP。关系有端点约束，仍是候选。跨窗合并、同类重叠抑制、学习型局部候选补全和同检测记录原文绑定形成实体输出。下部病例分支使用自己的抽取器；文本772维、预测证据473维分别投影到192维，经门控和分支概率融合，再输出分层四分类和辅助线索。分支依据真实验证选fusion。新的实体纠错没有接入病例特征，不画出虚假的端到端共享关系。',['architecture','model_report','architecture_network','architecture_fusion','architecture_ner_config','architecture_case_config']);
 text(s,'ner-branch-title','实体／属性／关系抽取分支',198,184,1010,34,23,C.blue,true);
 const input=node(s,'exact-text','病历原文\n字符坐标',72,290,108,96,{size:23});
 const tok=node(s,'token-windows','分词与滑窗\n'+a.ner.max_length+' token\n重叠'+a.ner.stride,198,260,134,102,{size:23});
 const encoder=node(s,'mmbert-encoding','mmBERT编码\nToken表征',352,260,137,102,{size:23});
 const spans=node(s,'span-scoring','起止位置打分\n49类、秩32\n跨度≤48',511,219,172,95,{size:23});
 const representation=node(s,'entity-representation','实体表示256维\n起／终／均值\n＋标签嵌入',511,353,172,95,{size:23});
 const entities=node(s,'entity-head','实体候选\nSigmoid阈值\n字符边界修正',710,219,188,95,{size:23});
 const attributes=node(s,'attribute-heads','9个属性分类头\n限定标签作用域',710,343,188,78,{size:23});
 const relations=node(s,'relation-head','5关系＋无关系\n实体对＋区间表征\n端点约束＋MLP',710,433,188,96,{size:22});
 const corrected=node(s,'corrected-records','跨窗合并、重叠抑制\n学习型局部候选补全\n同记录原文绑定校正\n→实体／属性／关系',967,288,241,161,{size:23,fill:'#EDF7F5'});
 [[input,tok],[tok,encoder],[encoder,spans],[spans,entities],[representation,attributes],[representation,relations],[entities,corrected],[attributes,corrected],[relations,corrected]].forEach(([from,to])=>connect(s,from,to));
 connect(s,spans,representation,'bottom','top');
 connect(s,encoder,representation,'bottom','left');
 connect(s,representation,entities,'top','bottom');
 text(s,'case-branch-title','病例判别分支：使用专用抽取器的预测证据',198,540,1010,32,22,C.teal,true);
 const caseEncoder=node(s,'case-extractor','病例专用\nmmBERT抽取器',198,585,178,67,{size:22,fill:'#EDF7F5'});
 const features=node(s,'case-features','文本 '+a.case.text_size+'维\n预测证据 '+a.case.evidence_size+'维',399,585,178,67,{size:22,fill:'#EDF7F5'});
 const projections=node(s,'case-projection','双路投影\n各'+a.case.hidden_size+'维',600,585,150,67,{size:22,fill:'#EDF7F5'});
 const gate=node(s,'case-gated-fusion','门控与分支融合\n验证选择 fusion',773,585,185,67,{size:22,fill:'#EDF7F5'});
 const decisions=node(s,'case-decision-head','分层病例四分类\n症候／检出辅助线索',981,585,227,67,{size:22,fill:'#EDF7F5'});
 connect(s,input,caseEncoder,'bottom','left',C.teal);
 [[caseEncoder,features],[features,projections],[projections,gate],[gate,decisions]].forEach(([from,to])=>connect(s,from,to,'right','left',C.teal));
 text(s,'training-code','开发：参考转换与患者分组→抽取／融合训练→验证选模→权重重载与逐标签评估',72,667,1136,25,18,C.muted);
}
{
 const s=page('标注指南内容、标签覆盖与研发方法','标注规范','当前指南v2.2.1草案，研发通过业务规则、标签边界、探索试标、真人分歧核查及版本修订。49实体分为症状与疾病14、暴露与时间6、测量与数值8、病原体21，数量从当前Schema计算。9区域属性、5关系及病例4分类分别规定作用域、证据与边界。存在/否定、时间、病程、条件、假设、主体与检验结果/标本/方式不能混计，检测结果须绑定同条记录。历史探索试标与真人数据来源分别记录。',['guide','dictionary','schema']);
 text(s,'schema-contract','49类实体  ·  9项属性  ·  5类关系  ·  病例四分类',72,186,1136,48,31,C.blue,true);
 const counts=d.schema_content_groups;
 chart(s,'annotation-schema-content',counts.map(r=>r.label),[{name:'实体标签数',values:counts.map(r=>r.count),fill:C.blue}],{x:72,y:295,w:482,h:239,max:25,axisSize:20});
 text(s,'schema-chart-caption','实体标签的业务内容分布',72,247,497,39,24,C.navy,true);
 table(s,'guide-operational-rules',[['标注对象','必须明确的内容'],['实体','标签含义、原文字符跨度\n最小片段、术语与边界'],['9项属性','存在／时间／病程／条件／假设／主体\n结果／标本／方式'],['5类关系','发生／起始／结束时间\n持续时长／测量'],['病例判别','目标病例信号／非目标\n待专业复核／信息不足']],{x:609,y:248,w:599,h:288,cols:[1,3.7],body:23,header:23,compact:true});
 const methods=[['业务规则梳理','任务与标签定义'],['探索试标','术语与边界分歧'],['双标反馈','原文回读与核查'],['版本修订','规则与配置核对'],['可执行合同','标注、训练和评价']];
 const stages=methods.map((r,i)=>node(s,'guide-development-'+i,r.join('\n'),72+i*234,570,200,75,{size:22}));
 stages.slice(1).forEach((n,i)=>connect(s,stages[i],n));
 note(s,'实务规则：检出词不等于阳性；否定、既往及主体分别记录；检测结果绑定同条记录',660);
}
{
 const s=page('疾控、医疗与社区共同参与标注建设','组织与质控','负责人名单涉及7个区22人，区疾控18人、医院2人、社区卫生服务中心2人。表中单位名称来自负责人名单，只显示公开单位与汇总，不显示个人姓名和电话。疾控覆盖嘉定、宝山、虹口、松江、普陀、奉贤、青浦；医疗为上海市普陀区中心医院和嘉定区中心医院；社区为松江佘山镇与方松街道社区卫生服务中心。名单人数不同于到课、工作量或专家角色，未解释原名单末尾未命名字段。9月中旬开展三类培训；双标对照与专家核查工具已开发，负责人确认专家核查已开展。',['team','team_organization_details','freeze']);
 text(s,'team-headline','7个区、22人  ·  区疾控18人＋医院2人＋社区2人',72,189,1136,49,32,C.blue,true);
 table(s,'participating-organizations',[['单位类别','人数','来源单位与覆盖范围'],...d.team_organization_details.categories.map(r=>[r.label,String(r.people),r.display])],{x:72,y:269,w:711,h:256,cols:[1.1,.45,3.3],body:23,header:23,compact:true});
 text(s,'district-chart-title','各区团队人数（名单口径）',825,257,383,40,23,C.navy,true);
 chart(s,'district-team',Object.keys(d.team.districts),[{name:'团队人数',values:Object.values(d.team.districts),fill:C.blue}],{x:816,y:315,w:392,h:210,max:8,axisSize:18});
 text(s,'training-time','9月中旬开展项目培训',72,553,1136,41,27,C.teal,true);
 const topics=d.team.training_topics.map((r,i)=>node(s,'training-topic-'+i,r,72+i*393,602,350,58,{size:24,fill:'#EDF7F5'}));
 topics.slice(1).forEach((n,i)=>connect(s,topics[i],n,'right','left',C.teal));
 text(s,'team-quality-controls','质量控制：同例双人标注→差异对照→专家核查→版本冻结',72,666,1136,27,20,C.muted);
}
// 6–10. Latest paired experiment and tool capabilities.
{
 const c=d.long_context.comparison,sel=d.long_context.selection;
 const s=page('长上下文适配与配对训练试验','模型试验','10月12日刚完成384与8192 token配对重训。同一初始已训练权重、相同患者划分与训练样本，保留全文，真实验证选epoch、阈值与病例分支。窗口长度改变监督重复和更新预算，不能作为单因子严格机制证明。实际8192 token前向反向、有限梯度和保存重载已通过。两组实体验证为88.25%和84.66%，开发实体76.15%和77.58%，病例macro F1为46.35%和52.99%。套件内部依据验证均选384。只放宽旧权重推理到8K会降为66.87%，容量不能当作质量保证。本轮没有用开发测试最高分替换已有组合方案。',['long_context_comparison','long_context_selection','long_context_preflight','long_context_reload']);
 text(s,'context-capability','已完成8192 token实际训练与保存重载验证',72,192,1136,61,32,C.blue,true);
 table(s,'paired-context-results',[['训练窗口','实体验证F1','实体开发F1','病例开发macro F1'],...['384','8192'].map(k=>[k+' token',pct(sel.components[k].validation_entity_f1),pct(c['retrained_'+k].entities.f1),pct(c['retrained_'+k].selected_case.macro_f1)])],{y:290,h:211,cols:[1.2,1.2,1.2,1.8],body:28,header:26});
 text(s,'context-inference-only','旧权重仅放宽推理至8192：实体F1 '+pct(c.initial_inference_8192.entities.f1),72,546,1136,64,29,C.navy);
 note(s,'套件内实体与病例均依据验证选384；保留既有组合方案，本批仍为开发评价');
}
{
 const s=page('从Label Studio导出到可训练数据','数据工具','现有多表整理生成完全相同文本与任务，导出审计不自动选第一份标注，也不把预测当人工答案；以经人工核查参考转换实体、属性、关系和病例字段，再按患者及完全相同文本连接组冻结。下面原文发热3天及位置0至2是虚构片段，表示字符偏移合同，不是新真实标注或完整JSON。原始输入、参考副本及派生输出分开留存，合并工具不是去标识化工具。',['schema','train','validation','test','freeze','data_conversion_module']);
 const labels=['原始多表','任务原文\nSchema快照','双标导出审计','人工参考选择','训练格式转换','患者分组／冻结'];
 const stages=labels.map((r,i)=>node(s,'data-processing-'+i,r,72+i*193,203,171,72,{size:22}));
 stages.slice(1).forEach((n,i)=>connect(s,stages[i],n));
 table(s,'export-training-contract',[['数据合同','Label Studio导出','训练与评价记录'],['原文','data.text = 发热3天','text = 发热3天；字符坐标不改写'],['实体跨度','start=0，end=2，labels=[发热]','entities保留[0,2,发热]及适用属性'],['关系与病例','关系端点／类型；病例选择','保留已知监督与未知项，不补虚假负例'],['训练划分','保留患者与原任务来源','按患者／相同原文分组，冻结清单与Schema']],{y:320,h:263,cols:[1,1.7,2.3],body:24,header:24,compact:true});
 text(s,'data-audit-evidence','可追溯产物：原始导出＋问题清单＋来源哈希＋最终参考＋冻结manifest',72,617,1136,44,25,C.blue,true);
 note(s,'表内原文与跨度为虚构格式片段；真实原文、患者标识和运行结果保留在受控output',665);
}
{
 const s=page('Label Studio配置与自研配套工具','标注工具','平台采用Label Studio，项目开发业务Schema配置、后端适配及导出审计、双标对照、审查与训练转换工具。新增mmBERT等方案已有离线抽取和实际重载，但未据此声称已经替换原在线后端。下面以业务环节和实际产物呈现项目开发工作。双标配对、核查及数据冻结走现有文件流程，没有自动医学裁决或自动回写Label Studio。',['schema','pipeline_verification','double_annotation_workflow','human_review_tool','data_conversion_module']);
 table(s,'annotation-tool-capabilities',[['业务环节','配置或自研组件','交互／处理能力','保留的产物'],['人工标注','Label Studio\n统一Schema配置','实体框选与属性选择\n关系及病例记录','任务JSON／原始双标'],['模型支撑','ML后端适配＋离线推理','预测格式转换、权重重载\n原始预测留存','预测JSON／模型版本'],['双标质控','导出审计＋差异对照工具','版本核对、标注人配对\n逐项定位与统计','分歧表／核查队列'],['数据交付','人工核查＋训练转换工具','确认修改与版本历史\n按患者分组冻结','最终参考／训练清单']],{y:216,h:326,cols:[1,1.5,2,1.45],body:23,header:24,compact:true});
 const stages=['平台标注与导出','自研双标对照','人工核查与留痕','参考冻结与训练'];
 const nodes=stages.map((r,i)=>node(s,'platform-cooperation-'+i,r,72+i*297,587,245,65,{size:23}));
 nodes.slice(1).forEach((n,i)=>connect(s,nodes[i],n));
 note(s,'新增组合模型的在线接入仍单独验收；平台采用、自研工具与离线模型成果分别说明',666);
}
{
 const s=page('双人标注流程与Label Studio配套开发','质量控制','同一原文任务按两人分别标注、保存两份结果，再由自研工具核对导出版本、实际人员、原文和Schema，按病例、严格实体、属性与关系四层定位分歧。两份标注来自不同账号并不能单独证明盲法或现场独立性，流程不声称已实现自动任务分配与盲法隔离。全文回读和专家核查也检查相互一致及共同漏标，最后形成参考副本、版本与训练冻结。项目开发的是围绕Label Studio导出的双标审计、对照、核查与数据处理工具；不自动作医学裁决或回写平台。',['double_annotation_workflow','human_review_tool','double_annotation_module','human_statistics','freeze']);
 const tasks=node(s,'same-case-tasks','同例任务\n原文＋配置',72,248,137,90,{size:23});
 const sideA=node(s,'annotator-a','标注A\n标注并保存',239,203,150,72,{size:23});
 const sideB=node(s,'annotator-b','标注B\n标注并保存',239,310,150,72,{size:23});
 const audit=node(s,'export-pair-audit','导出与配对\n人员与版本\n原文与配置',419,247,164,96,{size:22});
 const difference=node(s,'four-layer-difference','四层差异对照\n病例／实体\n属性／关系',613,247,177,96,{size:23});
 const review=node(s,'full-reading-review','全文回读＋核查\n分歧项、一致项\n共同漏标',820,247,177,96,{size:23,fill:'#EDF7F5'});
 const final=node(s,'final-reference','参考副本与版本\n冻结＋训练导出',1027,247,181,96,{size:23,fill:'#EDF7F5'});
 [[tasks,sideA],[tasks,sideB],[sideA,audit],[sideB,audit],[audit,difference],[difference,review],[review,final]].forEach(([from,to])=>connect(s,from,to));
 table(s,'self-developed-double-tools',[['自行开发环节','工具实现功能','可追溯证据'],['导出与配对','核对提交版本、标注人、原文及项目Schema','来源映射／问题清单'],['自动差异对照','严格跨度及标签、属性槽位、关系端点、病例结论','逐项分歧／逐标签统计'],['核查与留痕','A/B/参考同屏；确认、修改、暂缓；全文查漏','理由／人员／时间'],['冻结与转换','保留原双标；最终参考转换；患者分组与输入校验','参考JSON／冻结清单']],{y:420,h:220,cols:[1.05,3.2,1.25],body:23,header:23,compact:true});
 note(s,'平台导出→项目自研对照／核查→最终参考；医学答案由人员确认，原始双标保留',665);
}
{
 const s=page('专家核查工具：逐点编辑与版本留痕','质量控制','实际工具从已有双标及处理记录构建网页，按原文位置显示A/B与参考，核查实体、属性、关系、病例结论，并要求全文遗漏检查。核查支持确认、修改、暂缓，记录理由、人员、时间和版本，保存时检查版本冲突，审查历史与原始导出分开留存。图片是虚构数据的实际工具浏览器验证，非真实培训现场或专家签署照片。负责人确认专家核查已开展；当前冻结仍未独立专家签署，不能把活动状态替代医学金标验收。',['tool_screenshot','human_review_tool','human_review_module','freeze']);
 await image(s,d.assets.tool,'使用虚构数据的人工核查工具截图',72,200,670,327,{left:0,top:0,right:0,bottom:.64});
 text(s,'review-matrix-title','A/B/参考同屏定位，逐层核查',778,198,430,52,26,C.blue,true);
 table(s,'review-editing-matrix',[['核查','编辑与检查内容'],['实体','标签、跨度边界、新增与漏标'],['属性','存在、时间、主体与检测记录'],['关系','类型、端点及拓扑合法性'],['病例','四分类及支持证据与理由']],{x:778,y:270,w:430,h:249,cols:[1,3.8],body:23,header:23,compact:true});
 text(s,'synthetic-tool-caption','使用虚构数据的实际工具截图',72,532,670,32,20,C.muted);
 const states=['确认／修改／暂缓','人员、时间、理由','版本历史与冲突检查','导出参考与审查记录'];
 const nodes=states.map((r,i)=>node(s,'review-save-'+i,r,72+i*297,594,245,62,{size:23,fill:'#EDF7F5'}));
 nodes.slice(1).forEach((n,i)=>connect(s,nodes[i],n,'right','left',C.teal));
 note(s,'专家核查活动已开展；本批人工参考已冻结，独立专家签署状态另行确认',665);
}
// 11–14. Actual data, human quality and experimental protocol.
{
 const t=d.annotation_timing.summary;
 const s=page('标注进展与病历长度分布','标注进展','本批原始任务整合后182例、364份双人标注，涉及106名患者；人工审查确认182例，共11845点。12份导出218行，36行相同提交的重复容器被去重，保留182例，原文不清洗、不截断，字符长度按data.text实际计数。长度中位160.5字符、P95约5319，分布明显偏斜。人工确认与独立专家签署分别说明。',['reference','human_statistics','freeze','annotation_timing']);
 text(s,'progress-counts','182例病历  ·  364次原始双标  ·  '+num(d.reference_patients)+'名患者',72,191,1136,63,34,C.blue,true);
 chart(s,'emr-length-distribution',d.annotation_timing.length_histogram.map(r=>r.label),[{name:'病历数',values:d.annotation_timing.length_histogram.map(r=>r.count),fill:C.blue}],{x:72,y:292,w:755,h:286,max:160});
 text(s,'length-statistics','长度中位数\n'+t.length_median_chars.toFixed(1)+' 字符\n\nP95 '+Math.round(t.length_p95_chars)+' 字符',875,296,333,214,30,C.navy,true);
 text(s,'review-total',num(d.freeze.points)+'个审查点，人工最终参考已冻结',72,593,1136,48,29,C.teal,true);
 note(s,'横轴为原文字符长度区间；12份导出去重，原文不截断、不按token混计',651);
}
{
 const a=d.human_statistics.entity_agreement,c=d.human_statistics.case_agreement,points=d.human_statistics.point_statuses;
 const s=page('真人双标一致性与人工核查结果','标注质量','原始双标实体严格一致F1约31.03%，病例结论原始一致率约78.02%。两项统计任务和分母不同，不称为标注准确率。审查点认可10967、修改878，是审查处理分布，不能替代相互一致性或医学准确率。AI草稿参与人工参考形成，有依赖，符合度不作为独立AI准确率。',['human_statistics','freeze']);
 table(s,'human-quality',[['统计对象','结果','分母与含义'],['原双标实体严格一致F1',pct(a.symmetric_f1),'原始双方实体精确匹配'],['原双标病例结论一致率',pct(c.agreement),c.agree+'/'+c.n+'例结论相同'],['认可现有裁决',num(points.accepted),'审查点处理数'],['人工修改',num(points.modified),'审查点处理数']],{y:218,h:337,cols:[1.6,.7,1.7],body:26});
 note(s,'一致性用于定位规范与操作问题；共同漏标仍需全文回读和核查');
}
{
 const s=page('训练数据准备与患者分组','训练数据','182例真实病例按患者和完全相同全文的连接组划分为128/27/27，患者为73/16/17。生成1000条规则合成样本，只加入训练；混合训练1128，验证测试始终真实27例。不能把合成记录说成新增专家标注真实病例。完全相同文本检查不证明近重复全部排除，本批测试也已参与开发。',['train','validation','test','freeze']);
 chart(s,'data-splits',['真实训练','真实验证','真实开发测试'],[{name:'真实病例',values:[128,27,27],fill:C.blue}],{w:711,h:347,max:160});
 text(s,'synthetic-number','1,000',870,223,338,91,67,C.teal,true);
 text(s,'synthetic-caption','条规则合成样本\n仅加入训练',871,325,337,101,30,C.navy);
 text(s,'training-total','混合训练共1,128例',871,470,337,61,28,C.blue,true);
 note(s,'按患者分组；合成数据不进入真实验证和开发测试，最终验收另用新批次');
}
{
 const s=page('模型评价设计与指标口径','模型评价','各运行在同一27例真实开发数据及414实体参考上比较，保留患者分组、原文、Schema和模型版本。实体要求字符跨度和标签同时正确。病例四分类保留总体准确率、逐类P/R/F1与macro F1。属性仅已知槽位，关系参考主要正例。32/49类有实体参考，17类不作效果证明。前后为已训练模型纠错前后，不是随机头与生产模型比较。',['entity_comparison','test','pipeline_verification']);
 table(s,'evaluation-protocol',[['任务','主指标','本轮评价范围'],['实体抽取','严格跨度＋标签的P/R/F1','27例、414实体、32/49类有参考'],['病例判别','准确率、逐类P/R/F1、macro F1','四分类、真实27例'],['实体属性','已知参考槽位正确比例','同时要求参考实体匹配'],['实体关系','已知正例召回','完整P/F1缺足够正负参考']],{y:218,h:362,cols:[1,1.6,2],body:25});
 note(s,'本批已参与多轮开发；此处是阶段诊断结果，独立新批次验收尚未完成');
}
// 15–20. Current results, supported class counts and speed boundaries.
{
 const s=page('实体抽取严格F1达到'+pct(micro('after').f1),'实体结果','复用既有正则v0.1.0对同一人工参考重新评分，规则没有调整。正则59.70%，已有训练模型纠错前76.44%，组合实体方案82.55%。相对正则提升22.85个百分点，相对纠错前提升6.11个百分点。P/R分别80.65%和84.54%。学习型候选与确定性原文校正是组合，不把所有收益都归为新神经网络训练。',['entity_comparison','after_summary','pipeline_verification']);
 chart(s,'entity-micro-f1',['正则v0.1.0','纠错前模型','最新组合方案'],[{name:'严格实体micro F1',values:['regex','before','after'].map(n=>micro(n).f1),points:[{idx:0,fill:'#9BAEBB'},{idx:1,fill:C.blue},{idx:2,fill:C.teal}]}],{w:795,h:351,percent:true});
 text(s,'entity-precision','精确率 '+pct(micro('after').precision),925,241,283,102,32,C.navy,true);
 text(s,'entity-recall','召回率 '+pct(micro('after').recall),925,388,283,102,32,C.navy,true);
 text(s,'entity-errors','误报113→84，漏报88→64；收益来自学习型候选与原文校正的组合',72,587,1136,43,25,C.blue);
 note(s,'同一27例真实开发数据、414个参考实体；纠错前也是已训练模型');
}
{
 const labels=d.schema.controls.symptons_labels.filter(label=>d.entity_comparison.runs.after.per_label[label].support>0);
 const s=page('症状标签逐项比较','逐标签结果','主页面展示12类症状中本批有参考的7类，另5类无参考，完整49类及P/R/F1放附页。严格F1同时要求跨度和标签正确，不评价当前患者症状是否存在。低支持标签的100%不证明普遍能力。正则、纠错前及最新组合始终同一批原文和参考。',['entity_comparison','schema']);
 const values=[['症状标签','参考数','正则F1','纠错前F1','最新F1'],...labels.map(label=>[label,String(d.entity_comparison.runs.after.per_label[label].support),...['regex','before','after'].map(name=>pct(d.entity_comparison.runs[name].per_label[label].f1,1))])];
 table(s,'symptom-labels',values,{y:196,h:420,cols:[2.2,.65,.85,.95,.85],body:24,header:23});
 note(s,'展示12类症状中有参考的7类；另5类无参考见附表，不能作为效果证明');
}
{
 const attrs=d.after.pathogen_attributes,rel=d.after.relations;
 const s=page('检测属性与关系结果','结构化结果','最新同记录绑定后检验结果115/117正确：阳性7/7来自3位患者，阴性98/100，无法判断10/10。具体标本仅1处参考，仍未识别；标本总体高比例主要由原文未说明构成，不证明多标本能力。关系已知正例召回101/152，缺完整无关系负例，不能报告完整精确率和F1。',['after_summary','model_report']);
 table(s,'detection-attributes',[['已知检验结果','正确／参考','正确比例'],...attrs.fields.test_result.choices.map(r=>[({positive:'阳性',negative:'阴性',unknown:'无法判断'})[r.option],r.correct+'/'+r.support,pct(r.known_slot_recall)])],{y:216,h:226,cols:[1.4,1,1],body:28});
 text(s,'positive-support','阳性7处来自3位患者；具体标本仅1处，尚未识别',72,477,1136,66,29,C.amber,true);
 text(s,'relation-scope','已知关系正例召回 '+rel.strict_hits+'/'+rel.known_positive_support+'（'+pct(rel.recall)+'）',72,560,1136,51,29,C.blue,true);
 note(s,'属性为已知参考槽位；关系完整P/F1暂不可评价');
}
{
 const cm=d.case;const options=cm.per_class.map(r=>r.label);
 const s=page('病例四分类与小模型评价','判别结果','实际保存的当前选中病例模型macro F1约59.00%、准确率70.37%，错误8/27。下面列逐类支持、预测混淆及P/R/F1。目标病例信号及待复核各只有4例。本轮聚焦文本和临床线索树试验macro F1为65.42%和64.50%，但验证没有超过原选中头，不根据开发测试最高分替换分类器。症候群辅助和检出分组不是独立病因金标。',['model_predictions','test','focused_case','trees_case']);
 text(s,'case-summary','准确率 '+pct(cm.accuracy)+'，macro F1 '+pct(cm.macro_f1),72,190,1136,62,34,C.blue,true);
 const counts=(a,b)=>cm.confusion.find(r=>r.reference===a&&r.prediction===b)?.count??0;
 const abbreviations={'目标病例信号':'目标','非目标':'非目标','待专业复核':'复核','信息不足':'不足'};
 const values=[['参考类别','例数',...options.map(c=>'预测'+abbreviations[c]),'P / R / F1'],...cm.per_class.map(r=>[r.label,String(r.support),...options.map(c=>String(counts(r.label,c))),[r.precision,r.recall,r.f1].map(v=>v==null?'—':(100*v).toFixed(1)).join(' / ')])];
 table(s,'case-confusion-and-quality',values,{y:271,h:278,cols:[1.7,.5,.8,.9,.8,.8,1.8],body:21,header:20});
 text(s,'recent-trials','近期小模型试验：聚焦文本 '+pct(d.recent_case_trials.focused.macro_f1)+'；临床线索树 '+pct(d.recent_case_trials.trees.macro_f1),72,583,1136,50,27,C.navy);
 note(s,'当前模型依验证结果保留；本批真实开发病例少，测试较高分支不自动替代');
}
{
 const t=d.annotation_timing.summary;
 const s=page('人工标注记录耗时与长度的关系','标注耗时','12份原始导出，经重复容器及提交内容核对后182例、364次非取消双标，所有lead_time有效且无版本冲突。每次记录耗时中位64.94秒，P95约39.22分钟。关系图每例只用两人耗时均值，不将两个相关标注当独立病历；Spearman约0.71，Pearson约0.52。为展示完整长尾，散点两个轴取log10，左边原文字符，纵轴记录分钟。79次不足10秒、13次至少1小时，均保留，不能视为实际连续工时或纯人工效率。',['annotation_timing']);
 text(s,'timing-median','单次中位 '+(t.annotation_median_seconds/60).toFixed(2)+' 分钟；P95 '+(t.annotation_p95_seconds/60).toFixed(2)+' 分钟',72,187,1136,54,32,C.blue,true);
 text(s,'timing-hist-title','364次标注：记录耗时分布',72,263,530,42,26,C.navy,true);
 chart(s,'annotation-time-distribution',d.annotation_timing.annotation_time_histogram.map(r=>r.label.replace('分钟','分')),[{name:'标注次数',values:d.annotation_timing.annotation_time_histogram.map(r=>r.count),fill:C.teal}],{x:72,y:318,w:531,h:261,max:180,axisSize:18});
 text(s,'timing-scatter-title','182例：长度与双人平均记录耗时',657,263,551,47,25,C.navy,true);
 const cases=d.annotation_timing.case_rows.filter(r=>r.paired_mean_seconds!=null);
 scatter(s,'length-vs-human-time',cases,{x:685,y:329,w:507,h:247,xValue:r=>Math.log10(r.characters),yValue:r=>Math.log10(r.paired_mean_seconds/60)+2,color:C.blue,xMin:1});
 text(s,'human-time-axis','对数轴：横轴2/3/4=100/1000/10000字\n纵轴2/3/4=1/10/100分（已平移2）',659,582,549,65,18,C.muted);
 text(s,'time-relation-summary','Spearman ρ = '+t.spearman_case_length_vs_paired_mean.toFixed(2)+'；Pearson r = '+t.pearson_case_length_vs_paired_mean.toFixed(2),72,612,1136,43,27,C.blue,true);
 note(s,'保留79次不足10秒、13次至少1小时的记录；lead_time不等同实际操作工时',657);
}
{
 const v=d.model_speed.summary;
 const s=page('当前组合模型：不同长度的预测速度','运行速度','本次实际重新加载当前选中组合模型，先与原新加载推理路径核对27例输出一致，再在本机RTX4070TiSUPER预热、权重常驻，182份完整原文随机顺序每例测3次，以逐例中位数作图。包含分词、所有滑窗编码、解码、病例融合、候选补全及原文绑定，CUDA同步计墙钟时间；加载、哈希校验、网络、排队均不计入。图表为长度分组P50和P95，显示个别长文本的成本。单机串行测量不证明医院承载，也未配对指定通用大模型。',['model_speed','model_speed_receipt']);
 const groups=d.model_speed.length_groups.filter(r=>r.cases>0);
 chart(s,'model-speed-by-length',groups.map(r=>r.label),[{name:'中位耗时 ms',values:groups.map(r=>r.median_ms),fill:C.blue},{name:'P95耗时 ms',values:groups.map(r=>r.p95_ms),fill:C.teal}],{x:72,y:253,w:774,h:320,max:Math.ceil(Math.max(...groups.map(r=>r.p95_ms))/100)*100,legend:true,labels:false});
 text(s,'model-speed-chart-title','全文字符长度区间：组内中位数与P95（毫秒）',72,191,1136,55,28,C.navy,true);
 text(s,'latency-summary','全体 P50 '+v.p50_ms.toFixed(1)+' ms\n全体 P95 '+v.p95_ms.toFixed(1)+' ms',891,264,317,108,29,C.blue,true);
 text(s,'serial-throughput','串行约 '+v.serial_cases_per_second.toFixed(2)+' 篇/秒\n182例，每例实测3次',891,411,317,91,27,C.navy);
 text(s,'llm-status','指定大模型对照：待测\n同资源医院承载：待测',891,543,317,90,24,C.navy);
 text(s,'latency-sample-counts','各长度组样本数：'+groups.map(r=>r.cases).join(' / '),72,603,770,39,22,C.muted);
 note(s,'RTX4070 Ti SUPER（16GB），全流程预热后单例串行；不含加载、网络与排队',651);
}
// 21. Close with concrete work, not a request for resources.
{
 const s=page('下一步工作','后续计划','围绕真实少数类和复杂检测记录补数据；回读标签与原文冲突，再基于完整折外抽取特征改进病例判断。关系补完整正负参考，属性补标本和方式。使用未参与开发新批次独立评价，再做模型服务和业务接入，测指定本地大模型及同资源负载。未承诺具体性能和医院倍数，本次不提出国家疾控局支持诉求。',['model_report','pipeline_verification']);
 rows(s,[['补真实覆盖','扩充目标／待复核病例、低频症状及复杂检测记录'],['改模型与证据','核查参考疑点，完善关系参考及病例证据融合'],['开展独立评价','使用未参与开发的新批次，分任务验证质量'],['验证业务接入','测试模型服务、指定大模型速度及同资源承载']],{labelWidth:290,rowH:99});
}
// 22–25. Complete editable 49-label P/R/F1 tables.
const all=d.schema.labels;
if(all.length!==49)throw Error('Expected all 49 labels');
for(let part=0;part<4;part++){
  const start=part*13,labels=all.slice(start,start+13);
  const s=page('逐标签完整对照 '+(part+1)+'/4','附表','这四页完整保留49类实体的参考数、正则/纠错前/最新组合的精确率、召回率、F1及最新相对正则F1差值。严格跨度和标签匹配，百分数以一位小数呈现。无参考类保持—，误报仍纳入总体计数。数据是同一真实开发集合，不是独立医学验收。',['entity_comparison']);
  const triplet=r=>[r.precision,r.recall,r.f1].map(v=>v==null?'—':(v*100).toFixed(1)).join('/');
  const values=[['实体标签','参考数','正则 P/R/F1','纠错前 P/R/F1','最新 P/R/F1','ΔF1'],...labels.map(label=>{
    const r=d.entity_comparison.runs.regex.per_label[label],b=d.entity_comparison.runs.before.per_label[label],a=d.entity_comparison.runs.after.per_label[label];
    return [label,String(a.support),triplet(r),triplet(b),triplet(a),a.f1==null||r.f1==null?'—':((a.f1-r.f1)*100).toFixed(1)];
  })];
  table(s,'all-labels-'+part,values,{y:193,h:430,cols:[2.25,.6,1.7,1.7,1.7,.7],body:20,header:19,compact:true});
  note(s,'P/R/F1单位为%；ΔF1为最新相对正则的百分点变化；—为不可评价',666);
}

if(p.slides.items.length!==25)throw Error('Slide count is not 25');
await fs.mkdir(build,{recursive:true});await fs.mkdir(path.join(workspace,'final'),{recursive:true});
await fs.writeFile(path.join(workspace,'storyline.json'),JSON.stringify(plan,null,2));
await fs.writeFile(path.join(workspace,'speaker_notes.md'),plan.map((r,i)=>'# '+r.slide+'. '+r.title+'\n\n'+p.slides.items[i].speakerNotes.text+'\n').join('\n'));
const candidate=path.join(build,'candidate.pptx');await (await PresentationFile.exportPptx(p)).save(candidate);
console.log('DRAFT_EXPORTED',25);
const finalPath=path.join(workspace,'final',args['output-name']||'国家疾控局来访汇报_整合版25页_20261014.pptx');
const unique=a=>[...new Set(a)];
await utils.finalizePresentation({workspaceDir:workspace,candidatePath:candidate,finalPath,pythonExecutable:args['runtime-python'],integrityValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...unique(tableOwners).flatMap(n=>['--require-native-table-slide',String(n)])],explicitTotalSlideCount:25,requiredNativeTableOwnerSlides:unique(tableOwners),requiredNativeChartOwnerSlides:unique(chartOwners),materializeLiteralChartWorkbooks:true,fontPolicy,verifyArtifactToolImport:true,receiptPath:path.join(build,'presentation.validation.json')});
console.log('FINALIZED',finalPath);
const finalDeck=await PresentationFile.importPptx(await FileBlob.load(finalPath));
await fs.mkdir(path.join(build,'previews'),{recursive:true});
for(const [i,s] of finalDeck.slides.items.entries()){
 const png=await finalDeck.export({slide:s,format:'png',scale:1});
 await fs.writeFile(path.join(build,'previews',String(i+1).padStart(2,'0')+'.png'),new Uint8Array(await png.arrayBuffer()));
 const layout=await s.export({format:'layout'});await fs.writeFile(path.join(build,'previews',String(i+1).padStart(2,'0')+'.layout.json'),await layout.text());
 console.log('RENDERED',i+1);
}
await fs.writeFile(path.join(workspace,'presentation_manifest.json'),JSON.stringify({batch_id:d.batch_id,stage:'delivery',run_id:path.basename(workspace),status:'created_pending_visual_review',created_at:new Date().toISOString(),slides:25,scope:d.scope,evidence_cutoff:d.evidence_cutoff,input_bundle_sha256:await digest(args.bundle),input_sha256:d.input_sha256,code_sha256:await digest(new URL(import.meta.url)),code_commit:d.code_commit,uncommitted_state:d.working_tree,font_policy:fontPolicy,native_chart_slides:unique(chartOwners),native_table_slides:unique(tableOwners),final_path:finalPath,final_sha256:await digest(finalPath),rendered_from_final:true,powerpoint_application_check:false,validation_receipt:path.join(build,'presentation.validation.json')},null,2));
console.log('PRESENTATION_COMPLETE',finalPath);
