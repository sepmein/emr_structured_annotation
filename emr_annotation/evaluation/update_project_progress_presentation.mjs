/** Update the existing project deck in place in memory; preserve its layout/assets.
 * Only reviewed aggregate evidence is read. Export into a fresh delivery run. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';

const args={};
for(let i=2;i<process.argv.length;i+=2)args[process.argv[i].replace(/^--/,'')]=process.argv[i+1];
for(const k of ['source','snapshot','verification','before-summary','after-summary','workspace','skill-dir','runtime-python','source-tree'])if(!args[k])throw Error('Missing --'+k);
const read=async p=>JSON.parse(await fs.readFile(p,'utf8'));
const hash=async p=>createHash('sha256').update(await fs.readFile(p)).digest('hex');
const workspace=path.resolve(args.workspace),build=path.join(workspace,'.codex_build');
const snapshot=await read(args.snapshot),verification=await read(args.verification);
const previous=await read(args['before-summary']),current=await read(args['after-summary']);
if(!Object.values(verification.frozen_files_unchanged).every(Boolean)||!verification.entities_exact||!verification.case_decisions_exact)throw Error('Missing verified freeze/reconstruction evidence');
const rows=k=>snapshot.queries[k].rows;
const entities=rows('entities'),before=entities[0],after=entities.at(-1),cases=rows('cases');
const positiveBefore=previous.pathogen_attributes.fields.test_result.choices.find(r=>r.option==='positive');
const positiveAfter=current.pathogen_attributes.fields.test_result.choices.find(r=>r.option==='positive');
if(before.support!==after.support||cases.filter(r=>r.selected).length!==1)throw Error('Comparison population or selection mismatch');
const C={navy:'#143449',blue:'#176B92',teal:'#15948C',amber:'#C97C18',muted:'#647581',grid:'#DCE4E8'};
const pct=v=>(v*100).toFixed(2)+'%',literal=v=>Number(v.toPrecision(15));
const delta=(after.f1-before.f1)*100;
const p=await PresentationFile.importPptx(await FileBlob.load(args.source));
if(p.slides.items.length!==11)throw Error('Expected the existing 11-slide project deck');
const utils=await import(pathToFileURL(path.join(args['skill-dir'],'container_tools/artifact_tool_utils.mjs')).href);
const font=utils.resolvePresentationFont({fontFamily:'Microsoft YaHei'});
const fontPolicy={basis:'reference',families:[font],referencePath:path.resolve(args.source),referenceSha256:await hash(args.source)};
const layouts=[];
await fs.mkdir(path.join(build,'before'),{recursive:true});
for(const [i,s] of p.slides.items.entries()){
 const layout=await s.export({format:'layout'});layouts.push(JSON.parse(await layout.text()));
 await fs.writeFile(path.join(build,'before',`${String(i+1).padStart(2,'0')}.layout.json`),JSON.stringify(layouts[i],null,2));
}
function shape(n,name){
 const e=layouts[n-1].elements.find(r=>r.name===name&&r.kind==='textbox');
 if(!e)throw Error(`Missing source anchor ${n}:${name}`);
 return {target:p.resolve(e.id),original:e};
}
const edits=[];
function text(n,name,value,style={}){
 const {target,original}=shape(n,name);edits.push({slide:n,name,original:original.text,replacement:value});
 target.text=value;
 target.text.style={...original.style,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:0,...style};
}
function chart(n,categories,series,max){
 const e=layouts[n-1].elements.find(r=>r.kind==='chart');if(!e)throw Error('Missing native chart '+n);
 const c=p.resolve(e.id);if(c.series.items.length!==series.length)throw Error('Unexpected native series count');
 c.categories=categories;
 series.forEach((s,i)=>{const target=c.series.getItemAt(i);target.name=s.name;target.categories=categories;target.values=s.values.map(literal);if(s.percent)target.valuesFormatCode='0.00%';});
 if(max)c.yAxis={min:0,max,majorUnit:20,numberFormatCode:'0',textStyle:{fontSize:20,fill:C.muted},line:{fill:'none',width:0},majorGridlines:{fill:C.grid,width:1}};
 utils.applyPresentationChartFont(c,{fontFamily:font});
}
function notes(n,body,sources){p.slides.items[n-1].speakerNotes.text=body+'\n\n依据：\n'+sources.map(s=>path.resolve(s)).join('\n');}
const entitySources=snapshot.queries.entities.source.files.map(r=>r.path);
const caseSources=snapshot.queries.cases.source.files.map(r=>r.path);

text(1,'cover-status',`实体F1 ${pct(after.f1)}；病例分类尚未达到目标`);
text(1,'cover-date','2026年10月12日');
notes(1,'人工审查与训练评估流程已跑通。本次实体严格F1达到82.55%，病例四分类macro F1仍为59.00%，双目标尚未完成。数字来自本批已参与开发的27例，不是独立临床验收。封面沿用原概念插画。',[args.snapshot,args.verification]);

text(7,'title',`实体识别F1达到${pct(after.f1)}`);
text(7,'entity-delta','+'+delta.toFixed(2));
text(7,'entity-selected-score',pct(after.f1));
text(7,'entity-selected-label','组合方案的开发测试F1');
text(7,'entity-boundary','较本轮起点提升'+delta.toFixed(2)+'个百分点，独立新批次尚待验收');
chart(7,['现有模型','候选补全','原文约束','组合方案'],[{name:'严格实体F1',values:entities.map(r=>r.f1),percent:true}]);
notes(7,'同一27例开发测试、414个参考实体，严格字符范围与标签匹配。四个固定分支F1分别为76.44%、77.27%、82.01%、82.55%。方案与阈值先按训练/验证选择，开发错误启发了本轮设计，因此不能声称外部泛化达标。基座仍是mmBERT-base，没有与原版ModernBERT比较。',entitySources);

text(8,'title','实体误报与漏报同时减少');
text(8,'precision-heading','精确率同步提高');
text(8,'precision-before',pct(before.precision));
text(8,'precision-after',pct(after.precision));
text(8,'precision-label',`召回率\n${pct(before.recall)}→${pct(after.recall)}`,{fontSize:24});
text(8,'error-tradeoff',`误报${before.fp}→${after.fp}，漏报${before.fn}→${after.fn}，净增${after.tp-before.tp}个正确实体`);
chart(8,['误报实体','漏报实体'],[{name:'本轮起点',values:[before.fp,before.fn]},{name:'组合方案',values:[after.fp,after.fn]}],140);
notes(8,'学习型候选补全侧重时间/测量召回，明确原文和编号约束侧重误报。95/113个原误报属于数值或体温，35/88个原漏报为时间表达。组合方案TP326→350、FP113→84、FN88→64。净收益24个正确实体。编号约束同时删除了7个参考实体，保留复核疑点，原人工参考未修改。',[...entitySources,args['before-summary'],args['after-summary']]);

text(9,'title','病例分类仍低于80%—85%目标');
text(9,'selection-finding',`现有分类器${pct(cases.find(r=>r.selected).macro_f1)}，继续保留`);
text(9,'selection-boundary','新试验验证未超过现有模型，暂不替换');
chart(9,['保留现有','全文表征','聚焦文本','临床线索树'],[{name:'病例macro F1',values:cases.map(r=>r.macro_f1),percent:true}]);
notes(9,'本轮四分类macro F1：保留现有59.00%，全文与冻结编码器61.46%，聚焦文本LR65.42%，临床线索树64.50%。新病例头按患者3折OOF与真实验证选内部配置，验证仍未超过现有0.60，未按测试最高分改选。目标与复核各仅4个开发参考。历史文本向量与证据LR测试73.08%属于上一轮探索分支，也未被验证选中；本页只展示本次试验。病例分支仍使用其原专用抽取器，新实体纠错没有自动进入其训练特征。',caseSources);

text(10,'title','阳性误判已修复，少数属性仍待验证');
text(10,'section','检测属性与不足');
text(10,'positive-main',`${positiveAfter.correct}/${positiveAfter.support} 阳性识别正确`,{color:C.teal});
text(10,'specimen-gap','仅来自3位真实患者\n尚不足以验证广泛泛化');
text(10,'fusion-gap','标本仅1处具体参考\n该处仍未正确识别');
text(10,'attribute-denominators','检验结果115/117正确；2处病原实体漏报');
text(10,'acceptance-gap','具体标本与少见检测方式仍需新真实样本验证');
chart(10,['改进前阳性','改进后阳性'],[{name:'阳性已知槽位召回',values:[positiveBefore.known_slot_recall,positiveAfter.known_slot_recall],percent:true}]);
notes(10,'阳性1/7→7/7，纠正6处阳性误为阴性；7处来自3位患者。收益来自同条记录的明确结果绑定与参考区间排除，不能归因于未被验证接受的注意力头。总体检验结果115/117正确，余下2处来自实体缺失。标本114/117正确，但116个参考都是原文未说明，仅1个具体血液标本未识别。检测方式114/116，三项完整已知记录114/116，不是完整记录精确率/F1。病例与检测能力均需新真实批次和专家校准。',[args['before-summary'],args['after-summary'],args.snapshot]);

text(11,'next-detail-0','扩充目标、待复核与多样检测病例，开展专家校准');
text(11,'next-detail-1','标本、检测方式与多次结果按同条记录关联');
text(11,'next-label-2','改病例判断');
text(11,'next-detail-2','用患者折外预测训练融合，降低少数类错分');
notes(11,'下一轮优先补真实少数类和多样检测样本、复核保留的参考疑点，并用患者完整折外的纠错实体特征重新训练病例融合。实体查询注意力头本轮实际训练但验证未接受；阳性绑定已修复当前6处错误，不能继续写为尚未实现。对合成数据来源做固定患者折的分层消融。最后使用未参与开发的新批次分别验收实体micro F1和病例macro F1各80%—85%以上，当前双目标未完成。',[args.snapshot]);

await fs.mkdir(path.join(workspace,'final'),{recursive:true});
const candidate=path.join(build,'candidate.pptx'),finalPath=path.join(workspace,'final',args['output-name']||'肺炎病历结构化项目_阶段进展汇报_20261012更新.pptx');
const validationPath=path.join(build,path.basename(finalPath,'.pptx')+'.validation.json');
await (await PresentationFile.exportPptx(p)).save(candidate);
console.log('UPDATED_DRAFT',candidate);
const recovered=path.join(build,'candidate_with_source_workbooks_'+Date.now()+'.pptx');
execFileSync(args['runtime-python'],[path.join(args['source-tree'],'emr_annotation/evaluation/restore_presentation_workbooks.py'),'--source',args.source,'--candidate',candidate,'--output',recovered,'--receipt',path.join(build,'workbook_recovery.json')],{encoding:'utf8'});
// Source charts are complete literal metric snapshots with no formulas or
// external workbook links. Refresh their literal workbooks explicitly so the
// edited native charts and embedded Excel data agree across applications.
const result=await utils.finalizePresentation({workspaceDir:workspace,candidatePath:recovered,finalPath,
 pythonExecutable:args['runtime-python'],integrityValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','3'],
 requiredNativeTableOwnerSlides:[3],requiredNativeChartOwnerSlides:[4,5,7,8,9,10],materializeLiteralChartWorkbooks:true,fontPolicy,
 verifyArtifactToolImport:true,receiptPath:validationPath});
console.log('FINALIZED',result.finalPath,result.receiptPath);
const finalDeck=await PresentationFile.importPptx(await FileBlob.load(finalPath));
await fs.mkdir(path.join(build,'previews'),{recursive:true});
for(const [i,s] of finalDeck.slides.items.entries()){
 const stem=String(i+1).padStart(2,'0');const png=await finalDeck.export({slide:s,format:'png',scale:1});
 await fs.writeFile(path.join(build,'previews',stem+'.png'),new Uint8Array(await png.arrayBuffer()));
 const layout=await s.export({format:'layout'});await fs.writeFile(path.join(build,'previews',stem+'.layout.json'),await layout.text());
 console.log('RENDERED',i+1);
}
await fs.writeFile(path.join(workspace,'edits.json'),JSON.stringify(edits,null,2));
await fs.writeFile(path.join(workspace,'storyline.json'),JSON.stringify(finalDeck.slides.items.map((s,i)=>({slide:i+1,updated:[1,7,8,9,10,11].includes(i+1),preserved_layout:true})),null,2));
const inputs=['source','snapshot','verification','before-summary','after-summary'].map(k=>args[k]);
await fs.writeFile(path.join(workspace,'presentation_manifest.json'),JSON.stringify({stage:'delivery',run_id:path.basename(workspace),status:'created_pending_visual_review',created_at:new Date().toISOString(),slides:11,
 source_deck:path.resolve(args.source),source_deck_sha256:await hash(args.source),input_sha256:Object.fromEntries(await Promise.all(inputs.map(async f=>[path.resolve(f),await hash(f)]))),
 canonical_updater:'emr_annotation/evaluation/update_project_progress_presentation.mjs',updater_sha256:await hash(new URL(import.meta.url)),
 code_version:execFileSync('git',['rev-parse','HEAD'],{cwd:args['source-tree'],encoding:'utf8'}).trim(),uncommitted_state:execFileSync('git',['status','--porcelain'],{cwd:args['source-tree'],encoding:'utf8'}),
 edited_slides:[1,7,8,9,10,11],unchanged_slides:[2,3,4,5,6],native_charts:[4,5,7,8,9,10],native_tables:[3],font_policy:fontPolicy,
 metric_scope:'Previously used development batch; entity strict micro F1 and case macro F1 remain separate; detection values score known reference slots',
 literal_workbook_refresh:'Source charts are literal metric snapshots; no formulas or external links are replaced',
 final_path:finalPath,final_sha256:await hash(finalPath),validation_receipt:validationPath,rendered_from_final:true,powerpoint_application_check:false},null,2));
console.log('UPDATED_PRESENTATION',finalPath);
