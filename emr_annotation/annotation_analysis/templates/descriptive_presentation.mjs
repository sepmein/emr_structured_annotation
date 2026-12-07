// Editable two-page original annotation summary. No clinical text is embedded.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {Presentation, PresentationFile, FileBlob} from '@oai/artifact-tool';

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, val, i, all) => {
  if (val.startsWith('--')) acc.push([val.slice(2), all[i + 1]]);
  return acc;
}, []));
for (const key of ['summary', 'workspace', 'skill-dir', 'runtime-python']) {
  if (!args[key]) throw new Error('Missing --' + key);
}
const workspace = path.resolve(args.workspace), build = path.join(workspace, 'build');
await fs.mkdir(build, {recursive:true});
await fs.mkdir(path.join(workspace,'final'), {recursive:true});
const summary = JSON.parse(await fs.readFile(args.summary, 'utf8'));
const t = summary.totals;
const utils = await import(pathToFileURL(path.join(args['skill-dir'], 'container_tools/artifact_tool_utils.mjs')).href);
const font = utils.resolvePresentationFont({fontFamily:'Microsoft YaHei'});
const p = Presentation.create({slideSize:{width:1280,height:720}});
p.theme.defaultFont = font;
const C = {ink:'#143449', blue:'#176B92', pale:'#7AA6BE', amber:'#D99A36', grey:'#CED6DA', muted:'#5B6C78'};
const fmt = n => Number(n).toLocaleString('en-US');
const pct = (n,d) => (100*n/d).toFixed(1)+'%';
const value = (field,key) => summary.attribute_values.find(r=>r.field===field && r.value===key)?.count ?? 0;
const fieldTotal = field => summary.attribute_fields.find(r=>r.field===field).count;

function text(s,name,body,x,y,w,h,size=22,color=C.ink,bold=false){
  const shape=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  shape.text=body;
  shape.text.style={typeface:font,fontSize:size,color,bold,insets:0,verticalAlignment:'top',autoFit:'none',wrap:'square'};
  return shape;
}
function bar(s,name,rows,x,y,w,h,color){
  const plotted = [...rows].reverse();
  const chart=s.charts.add('bar',{
    position:{left:x,top:y,width:w,height:h},categories:plotted.map(r=>r.name??r.label),
    series:[{name:'标注次数',values:plotted.map(r=>r.count),fill:color}],hasLegend:false,
    barOptions:{direction:'bar',grouping:'clustered',gapWidth:55},
    xAxis:{visible:true,majorGridlines:null,textStyle:{fontSize:21,fill:C.ink},line:{fill:'none',width:0}},
    yAxis:{visible:false,textStyle:{fontSize:20,fill:C.muted},majorGridlines:null,line:{fill:'none',width:0},numberFormatCode:'0'},
    dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0',textStyle:{fontSize:21,fill:C.ink,bold:true}},
    chartFill:'none',plotAreaFill:'none',chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0},
  });
  utils.applyPresentationChartFont(chart,{fontFamily:font});
  return chart;
}
function distribution(s,name,field,states,y){
  const n=fieldTotal(field), colors=[C.blue,C.pale,C.amber,C.grey];
  text(s,name+'-heading',`${name}（n=${n}）`,654,y,570,29,23);
  const series=states.map((key,i)=>({name:key,values:[value(field,key)],fill:colors[i],
    dataLabels:{showValue:false,position:'center',textStyle:{fontSize:21,fill:i===0?'#FFFFFF':C.ink}},
    dataLabelOverrides:value(field,key)/n>=0.09?[{idx:0,text:`${key} ${pct(value(field,key),n)}`,position:'center',textStyle:{fontSize:21,fill:i===0?'#FFFFFF':C.ink}}]:[],
  }));
  const chart=s.charts.add('bar',{
    position:{left:646,top:y+36,width:590,height:54},categories:['已填写记录'],series,
    barOptions:{direction:'bar',grouping:'percentStacked',overlap:100,gapWidth:0},hasLegend:false,
    xAxis:{visible:false,majorGridlines:null,textStyle:{fontSize:20}},
    yAxis:{visible:false,majorGridlines:null,textStyle:{fontSize:20}},
    dataLabels:{showValue:false,position:'center',textStyle:{fontSize:21}},
    chartFill:'none',plotAreaFill:'none',chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0},
  });
  utils.applyPresentationChartFont(chart,{fontFamily:font});
  text(s,name+'-counts',states.map(key=>`${key}${value(field,key)}`).join('，'),654,y+92,568,53,20,C.muted);
}
const sources=summary.sources.map(r=>`${r.path}\nSHA256 ${r.sha256}`).join('\n');
function notes(s,body){
  s.speakerNotes.text=body+'\n\n统计口径：\n'+JSON.stringify(summary.definitions,null,2)+
    '\n\n显示用XML：'+JSON.stringify(summary.display_schema)+
    '\n此XML仅用于翻译选项别名与类别显示，未核实标注时项目配置。原始异常记录保留，不做医学筛选或裁决。\n\n来源文件：\n'+sources+
    '\n\n聚合数据：'+path.resolve(args.summary);
}

const s1=p.slides.add();s1.background.fill='#FFFFFF';
text(s1,'title','试标结果总览与实体标注分布',48,30,1180,58,45,C.ink,true);
text(s1,'scope',`2026年10月10日导出，${t.source_files}份文件去重后覆盖${t.projects}个项目、${t.annotator_accounts}个账号`,48,98,1180,32,22,C.muted);
const metrics=[['病历条数',t.records],['标注人次',t.annotation_person_times],['实体标注次数',t.entity_annotations],['属性填写次数',t.attribute_entries]];
metrics.forEach(([label,n],i)=>{
  text(s1,'metric-'+i,fmt(n),48+i*304,146,268,64,51,C.blue,true);
  text(s1,'metric-label-'+i,label,48+i*304,211,268,34,23,C.muted);
});
text(s1,'groups-heading','实体分类标注次数',48,272,570,36,25,C.ink,true);
text(s1,'labels-heading',`高频实体标签（共出现${t.observed_entity_labels}种）`,652,272,590,36,25,C.ink,true);
// Include all labels tied at the tenth position instead of silently dropping a tie.
const cut=summary.entity_labels[Math.min(9,summary.entity_labels.length-1)].count;
const top=summary.entity_labels.filter(r=>r.count>=cut);
bar(s1,'entity-groups',summary.entity_groups,36,314,586,305,C.blue);
bar(s1,'entity-labels',top,638,314,600,305,C.pale);
text(s1,'case-distribution',`病例判断（${t.case_decisions}份）：非目标${summary.case_decisions['非目标']}，信息不足${summary.case_decisions['信息不足']}，目标病例信号${summary.case_decisions['目标病例信号']}，待专业复核${summary.case_decisions['待专业复核']}`,48,632,1184,32,21,C.ink);
text(s1,'total-result-footnote',`共${fmt(t.result_records)}条标注结果，另含病例判断${t.case_decisions}条、关系${t.relations}条。双标分别计数，标注人次按已提交标注计。`,48,671,1184,27,18,C.muted);
notes(s1,'病历按项目ID+任务ID计数；182条文本也互不相同。项目225和228的36行重复任务导出已依据提交内容相同去重，228其中一任务仅drafts元数据不同。共21个completed_by账号，1号账号的人员角色未核实，不能称21位已核实人员。\n四类结果合计：实体'+t.entity_annotations+'+属性'+t.attribute_entries+'+病例判断'+t.case_decisions+'+关系'+t.relations+'='+t.result_records+'。\n实体按保存的标签实例计；分类按原控件归类，测量值及单位也是实体标签。Top10末位73次并列，共展示11个标签。\n分类明细：'+JSON.stringify(summary.entity_groups)+'\n高频标签：'+JSON.stringify(top)+'\n病例判断：'+JSON.stringify(summary.case_decisions)+'\n原始描述性统计不代表临床发生率或标注质量。');

const s2=p.slides.add();s2.background.fill='#FFFFFF';
text(s2,'title','属性填写次数与关键取值分布',48,30,1180,58,45,C.ink,true);
text(s2,'scope',`共${fmt(t.attribute_entries)}次属性填写，9个属性字段。取值比例以各字段已填写记录为分母。`,48,98,1180,34,22,C.muted);
text(s2,'attributes-heading','9项属性填写次数',48,164,548,36,25,C.ink,true);
text(s2,'values-heading','关键属性取值分布',654,164,570,36,25,C.ink,true);
bar(s2,'attribute-fields',summary.attribute_fields,36,216,554,359,C.blue);
distribution(s2,'存在状态','finding_context',['明确存在','明确不存在','可能存在','无法判断'],216);
distribution(s2,'时间属性','temporality',['当前','过去','无法判断'],352);
distribution(s2,'检验结果','test_result',['阴性','阳性','无法判断'],488);
const unspecified=value('specimen_type','原文未说明'),specN=fieldTotal('specimen_type');
text(s2,'specimen-finding',`标本类型：“原文未说明”${unspecified}/${specN}（${pct(unspecified,specN)}）。`,48,608,1180,32,22,C.ink);
text(s2,'method-finding',`检测方式：抗体IgM ${value('detection_method','抗体IgM')}次、核酸检测${value('detection_method','核酸检测')}次，占已填写检测方式的${pct(value('detection_method','抗体IgM')+value('detection_method','核酸检测'),fieldTotal('detection_method'))}。`,48,645,1180,32,22,C.ink);
text(s2,'denominator-footnote','属性适用范围不同，填写次数不等于完整率。图中比例反映原始标注取值，医学复核结果另行统计。',48,688,1180,23,17,C.muted);
notes(s2,'每条属性结果是一次字段填写，不是一个新增实体。全部4209条属性均有同份标注的实体region ID关联。范围或取值正确性未在本报告认证；不按当前配置对历史项目计算缺失率。\n9项属性及全部取值：'+JSON.stringify(summary.attribute_values,null,2)+'\n百分比分母：存在状态503、时间属性503、检验结果539、标本547、检测方式545。留空或不适用的实体槽位不在上述比例分母中，原文未说明是明确取值，不是漏填。\n其他属性取值明细保留在备注和聚合CSV中。\n关系总数351，已记录类型86，未记录类型265；本报告不制作全量关系类型分布图。');

const candidate=path.join(build,`candidate_${Date.now()}.pptx`);
await (await PresentationFile.exportPptx(p)).save(candidate);
console.log('DRAFT',candidate);
const finalPath=path.join(workspace,'final',args['output-name']??'试标结果描述性分析_两页.pptx');
const receipt=path.join(build,path.basename(finalPath)+'.validation.json');
await utils.finalizePresentation({
  workspaceDir:workspace,candidatePath:candidate,finalPath,
  pythonExecutable:args['runtime-python'],
  integrityValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit','--validate-bullet-geometry'],
  explicitTotalSlideCount:2,requiredNativeChartOwnerSlides:[1,2],requiredNativeTableOwnerSlides:[],
  materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[font]},
  verifyArtifactToolImport:true,receiptPath:receipt,
});
console.log('FINAL',finalPath);
const deck=await PresentationFile.importPptx(await FileBlob.load(finalPath));
await fs.mkdir(path.join(build,'previews'),{recursive:true});
for (const [i,s] of deck.slides.items.entries()){
  const png=await deck.export({slide:s,format:'png',scale:1});
  await fs.writeFile(path.join(build,'previews',`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
  const layout=await s.export({format:'layout'});
  await fs.writeFile(path.join(build,'previews',`slide-${i+1}.layout.json`),await layout.text());
  console.log('RENDERED',i+1);
}
const hash=async f=>createHash('sha256').update(await fs.readFile(f)).digest('hex');
await fs.writeFile(path.join(workspace,'manifest.json'),JSON.stringify({
  created_at:new Date().toISOString(),stage:'delivery',run_id:path.basename(workspace),
  summary:path.resolve(args.summary),summary_sha256:await hash(args.summary),
  analysis_manifest:path.join(path.dirname(args.summary),'manifest.json'),sources:summary.sources,
  author_script_sha256:await hash(new URL(import.meta.url)),slide_count:2,native_charts:6,
  final_path:finalPath,final_sha256:await hash(finalPath),validation_receipt:receipt,
  visual_review:'pending',rendered_from_final:true,powerpoint_application_check:false,
  historical_project_schema_verified:false,medical_validation:false,
},null,2));
