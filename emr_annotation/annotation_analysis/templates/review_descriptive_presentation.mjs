// Two editable outcome slides from a reconciled review summary.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {Presentation, PresentationFile, FileBlob} from '@oai/artifact-tool';

const args={};
for(let i=2;i<process.argv.length;i+=2) args[process.argv[i].replace(/^--/,'')]=process.argv[i+1];
for(const k of ['summary','workspace','skill-dir','runtime-python','source-tree']) if(!args[k]) throw new Error('Missing --'+k);
const workspace=path.resolve(args.workspace),build=path.join(workspace,'build');
await fs.mkdir(build,{recursive:true});await fs.mkdir(path.join(workspace,'final'),{recursive:true});
const summary=JSON.parse(await fs.readFile(args.summary,'utf8')),t=summary.totals,c=summary.case_comparison;
if(!Object.values(summary.validation).every(Boolean)) throw new Error('Unreconciled source summary');
const utils=await import(pathToFileURL(path.join(args['skill-dir'],'container_tools/artifact_tool_utils.mjs')).href);
const font=utils.resolvePresentationFont({fontFamily:'Microsoft YaHei'});
const p=Presentation.create({slideSize:{width:1280,height:720}});p.theme.defaultFont=font;
const C={ink:'#143449',blue:'#176B92',teal:'#15948C',muted:'#5B6C78',line:'#DCE4E8',light:'#EDF4F7'};
const num=n=>Number(n).toLocaleString('en-US');
function text(s,name,body,x,y,w,h,size=24,color=C.ink,bold=false){
  const o=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  o.text=body;o.text.style={typeface:font,fontSize:size,color,bold,insets:0,verticalAlignment:'top',autoFit:'none',wrap:'square'};
  return o;
}
function rule(s,y){s.shapes.add({geometry:'rect',position:{left:52,top:y,width:1176,height:2},fill:C.line,line:{fill:'none',width:0}});}
function bar(s,name,rows,x,y,w,h,color){
  const plotted=[...rows].reverse();
  const ch=s.charts.add('bar',{name,position:{left:x,top:y,width:w,height:h},
    categories:plotted.map(r=>r.label),series:[{name:'病历数',values:plotted.map(r=>r.count),fill:color}],hasLegend:false,
    barOptions:{direction:'bar',grouping:'clustered',gapWidth:75},
    xAxis:{visible:true,majorGridlines:null,line:{fill:'none',width:0},textStyle:{fontSize:22,fill:C.ink}},
    yAxis:{visible:false,min:0,majorGridlines:null,line:{fill:'none',width:0},textStyle:{fontSize:20,fill:C.muted},numberFormatCode:'0'},
    dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0',textStyle:{fontSize:24,fill:C.ink,bold:true}},
    chartFill:'none',plotAreaFill:'none',chartLine:{fill:'none',width:0},plotAreaLine:{fill:'none',width:0}});
  utils.applyPresentationChartFont(ch,{fontFamily:font});return ch;
}
const sources=Object.entries(summary.sources).map(([file,hash])=>file+'\nSHA256 '+hash).join('\n');
function notes(s,body){s.speakerNotes.text=body+'\n\n统计口径：\n'+JSON.stringify(summary.definitions,null,2)+'\n\n来源与哈希：\n'+sources+'\n\n分析汇总：'+path.resolve(args.summary)+'\n冻结日期：'+summary.freeze_created_at+'\n参考状态：'+summary.reference_status+'；expert_signed='+summary.expert_signed;}
const statusNote=summary.expert_signed?'来源：已签署复核参考。':'来源：2026年10月11日人工复核冻结参考；尚未记录独立专家签署。';

const s1=p.slides.add();s1.background.fill='#FFFFFF';
text(s1,'title',`${t.confirmed}例完成复核，形成统一参考结果`,52,32,1176,60,43,C.ink,true);
text(s1,'scope',`覆盖${t.projects}个项目，全部${t.cases}例完成审查确认；未确认${t.unconfirmed}例`,52,104,1176,34,23,C.muted);
const metrics=[['已确认病历',num(t.confirmed)+'例'],['完成核查点',num(t.points)+'个'],['最终参考实体',num(t.entities)+'个']];
metrics.forEach(([label,value],i)=>{text(s1,'metric-'+i,value,52+i*400,158,364,59,49,C.blue,true);text(s1,'label-'+i,label,52+i*400,223,364,34,23,C.muted);});
rule(s1,280);
text(s1,'outcome-heading','复核形成的主要结果',52,306,690,36,28,C.ink,true);
text(s1,'disagree-result',`${c.original_disagree}例原双标分歧形成统一结论`,52,360,704,40,28,C.ink,true);
text(s1,'outside-both',`其中${c.final_outside_both}例最终分类与双方原判均不同。`,52,407,704,40,24,C.muted);
text(s1,'agree-result',`${c.agree_changed}例原双标一致病例仍发生改判`,52,466,704,40,28,C.ink,true);
text(s1,'review-implication','复核需要同时检查一致项和阅读全文查漏。',52,513,704,44,24,C.muted);
text(s1,'reference-result',`最终参考保留${num(t.entities)}个实体，\n以及${num(t.positive_relations)}条正例关系。`,52,580,704,70,24,C.ink);
text(s1,'class-heading','复核后病例分类（例）',786,306,442,36,27,C.ink,true);
const classes=['非目标','信息不足','目标病例信号','待专业复核'].map(label=>({label,count:summary.case_decisions[label]??0}));
bar(s1,'final-case-distribution',classes,756,358,480,219,C.blue);
text(s1,'classification-note','“信息不足”和“待专业复核”是病例分类，\n上述病例均已完成本轮审查确认。',786,594,442,62,21,C.muted);
text(s1,'status-note',statusNote,52,681,1176,25,17,C.muted);
notes(s1,`讲述：本轮覆盖${t.projects}个项目、${t.cases}例，全部完成审查确认，核查${t.points}个追溯点。原双标病例判断存在${c.original_disagree}例分歧，现各例都有统一参考，其中${c.final_outside_both}例采用了双方原判之外的类别。更值得强调的是，原本${c.original_agree}例双方一致的病例中，${c.agree_changed}例最终分类仍发生变化。最终参考类别分布为${JSON.stringify(summary.case_decisions)}，这些类别是项目的病例信号判断，不是确诊患者比例。\n分母：最终分类共${t.cases}例；原双标一致改判${c.agree_changed}/${c.original_agree}；统一分歧结论${c.original_disagree}/${c.original_disagree}。全部人工确认不表示全部临床问题已经得到最终解答。原双标比较对象与人工点修改的比较对象不同。734条正例关系不证明关系负例或穷尽性监督完整。`);

const s2=p.slides.add();s2.background.fill='#FFFFFF';
text(s2,'title',`复核修改覆盖${t.modified_cases}例，集中在实体与属性`,52,32,1176,60,43,C.ink,true);
text(s2,'scope',`${num(t.modified_points)}个核查点记录为修改；点记录包含关联与连带修正，不等同独立错误数`,52,104,1176,36,23,C.muted);
const attr=summary.modifications.find(x=>x.category==='属性'),entity=summary.modifications.find(x=>x.category==='实体');
text(s2,'attribute-heading',`${attr.points}个属性核查点被修改`,52,173,710,40,28,C.ink,true);
text(s2,'attribute-body',`占全部修改点的${(100*attr.points/t.modified_points).toFixed(1)}%；存在状态、时间归属、\n事件主体及检测属性等字段需要重点核对。`,52,220,710,80,24,C.muted);
text(s2,'entity-heading',`${entity.points}个实体核查点被修改`,52,320,710,40,28,C.ink,true);
text(s2,'entity-body',`最终参考中另有${t.both_omitted_mentions}处实体未被原双标覆盖，\n涉及${t.both_omitted_cases}例，提示阅读全文查漏的必要性。`,52,367,710,80,24,C.muted);
text(s2,'chart-heading','人工修改涉及病历数（例）',798,173,430,35,25,C.ink,true);
const mods=[...summary.modifications].sort((a,b)=>b.cases-a.cases).map(r=>({label:r.category,count:r.cases}));
bar(s2,'modified-case-distribution',mods,774,220,462,207,C.teal);
text(s2,'chart-note','每类按病例去重；同一病例可涉及多类修正。',798,437,430,55,20,C.muted);
text(s2,'example-heading','典型案例：双方原判一致，复核后重新分类',52,470,1176,36,25,C.ink,true);
const e=summary.example;
const table=s2.tables.add({rows:2,columns:3,left:52,top:518,width:1176,height:92,
  columnTracks:[{mode:'fr',value:1},{mode:'fr',value:1},{mode:'fr',value:2.3}],
  values:[['原始双标','复核结果','冻结记录中的依据'],
          ['双方均为'+e.original,e.final,`“${e.focus}”：当前、明确存在；规则${e.rule}`]]});
table.borders.assign({fill:C.line,width:1,style:'solid'});
for(let r=0;r<2;r++) for(let k=0;k<3;k++){
  const cell=table.getCell(r,k);cell.fill=r===0?C.light:'#FFFFFF';
  cell.text.style={typeface:font,fontSize:r===0?21:23,color:C.ink,bold:r===0,insets:{left:12,right:12,top:8,bottom:8},verticalAlignment:'middle',autoFit:'none',wrap:'square'};
}
text(s2,'follow-up','规范改进重点：补充全文查漏、属性核对及病例分类边界的示例。',52,629,1176,38,25,C.ink);
text(s2,'baseline-note','修改点对照裁决草稿；分类变化对照原始双标。742处未覆盖实体包含草稿补充，并非全部为人工新增。',52,683,1176,25,17,C.muted);
notes(s2,`讲述：本轮人工修改共${t.modified_points}个核查点，覆盖${t.modified_cases}例。按点的类别分别为${JSON.stringify(summary.modifications)}。图按涉及病历数展示，每类去重，类别之间交叉，不可相加作为全部修改病例数。核查点以原始追溯点和最终草稿点组成，连带修改可能使一处实体变化影响多个属性或关系点，不能声称878个独立医学错误。\n最终参考有${t.both_omitted_mentions}处实体在双方原标中均无重叠跨度，涉及${t.both_omitted_cases}例。这是原始双标与最终参考的差异，包含AI草稿阶段补充；不是对专家独立发现能力的评价，也不能全部归因于人工新增。\n案例定位：${JSON.stringify(e)}。PPT只显示最小证据词组，不携带完整病例或患者标识。规则和理由来自冻结记录保留的裁决草稿，人工确认并未提供独立书面医学说明，不将其表述为独立专家意见。实体精确原文位置保留于分析汇总，可内部追溯。`);

const candidate=path.join(build,'candidate.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
console.log('DRAFT',candidate);
const final=path.join(workspace,'final',args['output-name']??'复核结果与主要修正_两页.pptx');
const receipt=path.join(build,'validation.json');
await utils.finalizePresentation({workspaceDir:workspace,candidatePath:candidate,finalPath:final,
  pythonExecutable:args['runtime-python'],integrityValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit','--validate-bullet-geometry','--require-native-table-slide','2'],
  explicitTotalSlideCount:2,requiredNativeChartOwnerSlides:[1,2],requiredNativeTableOwnerSlides:[2],
  materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,receiptPath:receipt});
console.log('FINAL',final);
const imported=await PresentationFile.importPptx(await FileBlob.load(final));
await fs.mkdir(path.join(build,'previews'),{recursive:true});
for(const [i,s] of imported.slides.items.entries()){
  const png=await imported.export({slide:s,format:'png',scale:1});
  await fs.writeFile(path.join(build,'previews',`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
  const layout=await s.export({format:'layout'});await fs.writeFile(path.join(build,'previews',`slide-${i+1}.layout.json`),await layout.text());
  console.log('RENDERED',i+1);
}
const hash=async file=>createHash('sha256').update(await fs.readFile(file)).digest('hex');
await fs.writeFile(path.join(workspace,'manifest.json'),JSON.stringify({stage:'delivery',run_id:path.basename(workspace),created_at:new Date().toISOString(),
  summary:path.resolve(args.summary),summary_sha256:await hash(args.summary),source_files:summary.sources,
  code_commit:execFileSync('git',['rev-parse','HEAD'],{cwd:args['source-tree'],encoding:'utf8'}).trim(),
  working_tree:execFileSync('git',['status','--porcelain'],{cwd:args['source-tree'],encoding:'utf8'}),
  author_script_sha256:await hash(new URL(import.meta.url)),parameters:args,final_path:final,final_sha256:await hash(final),
  slide_count:2,native_charts:2,native_tables:1,validation_receipt:receipt,
  final_slides_rendered:true,visual_review:'pending',powerpoint_application_check:false,expert_signed:summary.expert_signed},null,2));
