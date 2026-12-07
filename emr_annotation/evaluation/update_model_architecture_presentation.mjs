/** Refresh the Transformer-style slide from selected component configurations.
 * Uses configuration and implementation evidence only, never EMR input rows.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import {FileBlob, PresentationFile} from '@oai/artifact-tool';

const args=Object.fromEntries(process.argv.slice(2).reduce((r,v,i,a)=>{
  if(v.startsWith('--'))r.push([v.slice(2),a[i+1]]);return r;
},[]));
for(const key of ['source','selected-config','workspace','source-tree','skill-dir','runtime-python'])
  if(!args[key])throw Error('Missing --'+key);
const root=path.resolve(args['source-tree']),run=path.resolve(args.workspace);
const build=path.join(run,'.build'),finalDir=path.join(run,'final');
const read=async p=>JSON.parse(await fs.readFile(p,'utf8'));
const hash=async p=>createHash('sha256').update(await fs.readFile(p)).digest('hex');
const selected=await read(args['selected-config']);
const modular=await read(selected.baseline_case_config);
const nerPath=path.join(selected.base_extractor,'model_config.json');
const ner=await read(nerPath);
const casePath=path.join(modular.neural_path,'model_config.json');
const caseCfg=await read(casePath);
const basePath=path.join(ner.base_model_path,'config.json'),baseCfg=await read(basePath);
if(await hash(selected.baseline_case_config)!==selected.baseline_case_config_sha256)
  throw Error('Selected modular configuration hash differs');
if(await hash(casePath)!==modular.neural_config_sha256)throw Error('Case configuration hash differs');
if(modular.selected_case.family!=='neural'||modular.selected_case.branch!=='fusion')
  throw Error('This diagram requires the selected neural fusion branch');
if(!ner.boundary_refinement||!caseCfg.hierarchical_case)throw Error('Component structure differs');
const fields=Object.entries(ner.schema.fields).filter(([,v])=>v.per_region);
const K=ner.schema.labels.length,R=ner.schema.relations.length,d=baseCfg.hidden_size,N=baseCfg.num_hidden_layers;
const H=caseCfg.hidden_size;
await fs.mkdir(build,{recursive:true});await fs.mkdir(finalDir,{recursive:true});

const p=await PresentationFile.importPptx(await FileBlob.load(args.source));
const sourceLayout=await p.inspect({kind:'layout',maxChars:20000});
await fs.writeFile(path.join(build,'source-layout.ndjson'),sourceLayout.ndjson);
const s=p.slides.items[0];
if(s.frame.width!==1600||s.frame.height!==900)throw Error('Reference slide dimensions differ');
await fs.writeFile(path.join(build,'source-slide.png'),new Uint8Array(await (await p.export({slide:s,format:'png',scale:1})).arrayBuffer()));
await fs.writeFile(path.join(build,'source-slide.layout.json'),await (await s.export({format:'layout'})).text());
// Reuse the original first slide, theme, layout, title and subtitle objects.
// Deliver a single current architecture page, rather than the obsolete training page.
p.slides.keep([0]);
const keep=new Set(['title','subtitle','footer']);
const kept=s.shapes.items.filter(q=>keep.has(q.name));
if(kept.length!==3)throw Error('Reference heading objects were not retained');
const headingTexts=new Set(kept.map(q=>String(q.text)));
const snapshot=await p.inspect({select:'$.slides[0].elements[*]',include:['id','kind','text']});
p.delete(snapshot.records.filter(r=>!headingTexts.has(r.text)).map(r=>r.id));
const C={ink:'#172B43',muted:'#54677C',blue:'#245C91',blueFill:'#E7F0FA',green:'#317268',greenFill:'#EAF5F0',orange:'#B76A23',orangeFill:'#FFF0DE',line:'#71849A',light:'#F5F7FA'};
function text(name,x,y,w,h,value,size=24,color=C.ink,bold=false,align='left'){
  const q=s.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
  q.text=value;q.text.style={typeface:'Microsoft YaHei',fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',autoFit:'none',insets:0};return q;
}
function box(name,x,y,w,h,value,fill=C.blueFill,size=24,color=C.ink,bold=false){
  const q=s.shapes.add({geometry:'rect',name,position:{left:x,top:y,width:w,height:h},fill,line:{fill:C.line,width:1.4}});
  q.text=value;q.text.style={typeface:'Microsoft YaHei',fontSize:size,color,bold,alignment:'center',verticalAlignment:'middle',autoFit:'none',insets:8};return q;
}
function line(name,x1,y1,x2,y2,color=C.line,dashed=false,arrow=false){
  return s.shapes.add({geometry:'connector',name,kind:'straight',position:{left:Math.min(x1,x2),top:Math.min(y1,y2),width:Math.abs(x2-x1),height:Math.abs(y2-y1),horizontalFlip:x2<x1,verticalFlip:y2<y1},line:{fill:color,width:1.8,style:dashed?'dashed':'solid'},tail:arrow?{type:'triangle',width:'sm',length:'sm'}:{type:'none'}});
}
function chain(a,b,from='bottom',to='top',color=C.line){
  s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,line:{fill:color,width:1.8},tail:{type:'triangle',width:'sm',length:'sm'}});
}
const title=kept.find(q=>q.name==='title');title.text='mmBERT 结构化抽取与病例判别架构';
const subtitle=kept.find(q=>q.name==='subtitle');subtitle.text='跨度抽取识别实体，属性与关系头补充结构信息，独立融合分支判断病例类别';
const footer=kept.find(q=>q.name==='footer');footer.text='当前选用的离线组合方案   2026-10-12   ·   病例分支使用独立抽取器，最新实体纠错尚未接入其特征';
footer.text.style={typeface:'Microsoft YaHei',fontSize:18,color:C.muted,alignment:'left',verticalAlignment:'middle',autoFit:'none',insets:0};

// Left: preserve the reference's bottom-to-top, pre-norm Transformer drawing.
text('encoder-title',70,166,410,34,'mmBERT 双向编码器',27,C.blue,true,'center');
box('encoder-repeat-frame',68,306,405,318,'',C.light);
const input=box('exact-text',108,758,320,52,'完整病历原文',C.light,26);
const tokens=box('tokenizer-window',108,664,320,75,`Tokenizer + Embedding\n${ner.max_length} token窗口，${ner.stride}重叠`,C.blueFill,23);
const norm1=box('attention-norm',108,571,320,34,'LayerNorm',C.blueFill,22);
const attention=box('attention-rope',108,511,320,43,'多头自注意力 + RoPE',C.blueFill,23);
const add1=box('attention-add',108,468,320,28,'Add',C.greenFill,20);
const norm2=box('ffn-norm',108,421,320,32,'LayerNorm',C.blueFill,22);
const ffn=box('geglu',108,369,320,36,'GeGLU 前馈网络',C.blueFill,23);
const add2=box('ffn-add',108,326,320,28,'Add',C.greenFill,20);
const finalNorm=box('final-norm',108,268,320,31,'最终 LayerNorm',C.blueFill,21);
const hidden=box('context-H',88,211,360,43,`共享表征 H [L × ${d}]`,C.blueFill,25,C.blue,true);
for(const [a,b] of [[input,tokens],[tokens,norm1],[norm1,attention],[attention,add1],[add1,norm2],[norm2,ffn],[ffn,add2],[add2,finalNorm],[finalNorm,hidden]])chain(a,b,'top','bottom');
line('att-residual-a',268,619,83,619);line('att-residual-b',83,619,83,482);line('att-residual-c',83,482,108,482,C.line,false,true);
line('ffn-residual-a',268,462,455,462);line('ffn-residual-b',455,462,455,340);line('ffn-residual-c',455,340,428,340,C.line,false,true);
text('layer-count',476,447,55,33,`× ${N}`,23,C.muted,true);
text('attention-layout',69,629,415,26,'局部／全局注意力交替，12个注意力头',18,C.muted,false,'center');

// Middle: span classification replaces the old 99-class token BIO head.
text('span-title',550,166,395,34,'跨度实体抽取与表示',27,C.green,true,'center');
const span=box('span-head',550,211,395,90,`起点／终点低秩打分\n${K}种实体，秩32，跨度≤${ner.max_span_width} token`,C.greenFill,24);
const decode=box('span-decode',550,348,395,68,`Sigmoid + 阈值筛选\n当前阈值 ${ner.threshold}`,C.greenFill,24);
const rep=box('entity-256',550,450,395,82,'起点＋终点＋跨度均值\n拼接32维标签嵌入，投影为256维',C.greenFill,23);
const boundary=box('character-boundary',550,565,395,61,'起止字符边界修正头',C.greenFill,25);
chain(hidden,span,'right','left');chain(span,decode);chain(decode,rep);chain(rep,boundary);
text('span-equation',550,304,395,23,'Sₖ(i,j) = ⟨qₖ(i), kₖ(j)⟩ / √32 + 偏置',17,C.muted,false,'center');

// Right: scope-aware per-entity attributes and directed relation candidates.
text('head-title',1040,166,460,34,'实体属性与关系候选',27,C.orange,true,'center');
const attrs=box('attribute-heads',1040,211,460,101,`${fields.length}个实体属性分类头\n存在状态、时间、病程、条件、假设\n主体、检测结果、标本、检测方法`,C.orangeFill,23);
const relations=box('relation-head',1040,365,460,104,'有向实体对 + 区间上下文均值\nMLP：1280 → 256 → 6\n5类关系 + 无关系，Schema端点约束',C.orangeFill,23);
const output=box('structured-output',1040,529,460,97,'跨窗合并、同类重叠抑制\n局部候选补全、编号约束、检测状态绑定\n实体区间＋适用属性＋关系候选',C.orangeFill,23);
// Entity representation bus, and a separate H rail for relation context.
line('entity-bus-in',945,491,989,491,C.green);
line('entity-bus',989,261,989,491,C.green);
line('attrs-in',989,261,1040,261,C.green,false,true);
line('relations-in',989,417,1040,417,C.green,false,true);
line('relation-context-0',448,232,504,232);
line('relation-context-1',504,232,504,330);
line('relation-context-2',504,330,1270,330);
line('relation-context-3',1270,330,1270,365,C.line,false,true);
text('relation-context-label',1294,326,206,29,'H 提供区间上下文',18,C.muted,false,'right');
chain(relations,output);
line('attribute-out-0',1500,261,1540,261,C.orange);
line('attribute-out-1',1540,261,1540,576,C.orange);
line('attribute-out-2',1540,576,1500,576,C.orange,false,true);
line('boundary-output-a',945,595,1015,595);line('boundary-output-b',1015,595,1015,577);line('boundary-output-c',1015,577,1040,577,C.line,false,true);

// Bottom: original text feeds the separately checkpointed case extractor.
text('case-title',550,651,950,33,'病例判别分支（独立抽取器与融合权重）',26,C.blue,true);
const caseExtractor=box('independent-case-extractor',550,708,181,111,'专用 mmBERT\n跨度抽取器\n独立权重',C.blueFill,24);
const features=box('case-features',772,700,252,133,`文本特征 ${caseCfg.text_size}维\n768维表征＋4类概率\n结构证据 ${caseCfg.evidence_size}维\n状态、检出、关系与测量`,C.blueFill,21);
const fusion=box('case-fusion',1065,700,190,133,`双路投影各${H}维\n门控加权\n拼接分支概率\n融合表示 ${H}维`,C.greenFill,21);
const decision=box('hierarchical-four-class',1296,694,244,139,'分层病例四分类\n目标病例信号\n待专业复核\n非目标／信息不足\n辅助：症候群与检出',C.orangeFill,21);
line('raw-case-a',428,784,510,784);line('raw-case-b',510,784,510,763);line('raw-case-c',510,763,550,763,C.line,false,true);
chain(caseExtractor,features,'right','left');chain(features,fusion,'right','left');chain(fusion,decision,'right','left');

s.speakerNotes.text=`本页沿用原图的白底、蓝绿橙色和自下而上 Transformer 编码器表达，说明当前离线组合方案。\n`+
`左侧 mmBERT-base 的 ModernBERT 架构为${N}层、${d}维、12头，局部注意力128，每3层采用全局注意力。本页描述重复层的pre-norm结构，首层注意力前的额外LayerNorm省略。当前抽取器选用${ner.max_length} token窗口、${ner.stride} token重叠，完整原文滑窗。基座8192容量与已训练8192试验不等于当前组件已选用8192。\n`+
`实体头由start/end线性层生成各实体类型的32维向量，以缩放内积与类型/宽度偏置为跨度打分。Sigmoid后按验证选择的${ner.threshold}筛选。它取代旧版token BIO分类，49种实体不再展开为99个BIO类别。起点、终点、跨度均值及32维类型嵌入，经2336→256投影形成实体表示。字符边界头分别预测左右裁剪。\n`+
`${fields.length}个线性属性头由项目Schema动态创建，只输出适用实体作用域的字段：${fields.map(([name])=>name).join(', ')}。属性缺失监督不冒充阴性。关系头拼接两个256维实体表示及跨度间768维上下文，1280→256→${R+1}，只生成有向、符合类型端点的关系候选。真实关系负例不完整，图示不构成关系性能验收。\n`+
`实体结果先跨窗去重及同类重叠抑制，再用学习型字符TF-IDF＋逻辑回归局部候选头补全/过滤，并应用原文编号约束及同记录test_result绑定。新增补全实体可能尚无完整属性或关系。\n`+
`病例分支由独立checkpoint ${path.basename(caseCfg.extractor_path)}产生文本向量和结构证据。文本${caseCfg.text_size}维由跨窗首token表示均值768维与直接病例4类概率拼接。证据${caseCfg.evidence_size}维包含实体语义状态、病原检出、关系计数、测量数值及信息缺口。两路分别Linear/LayerNorm/GELU/Dropout投影${H}维，g=sigmoid(Linear([t;e]))。融合投影输入为[g*t;(1-g)*e;p_text;p_evidence]，之后得到${H}维融合表示。融合头分解信息不足、目标相关、目标/复核三项逻辑，组合出四类概率，并有辅助症候群、病原检出输出。当前选择neural/fusion。最新实体纠错输出没有重新送入其特征。直接case_head和其他小模型是保留的候选组件，本图呈现当前选择。\n`+
`代码来源：modernbert_ml_backend/modeling/schema_multitask.py；modeling/evidence_fusion.py；training/schema_experiment.py；training/hybrid_experiment.py；training/modular_evaluation.py；training/error_driven_inference.py；training/error_driven_experiment.py；emr_annotation/evaluation/explicit_evidence_binding.py。\n`+
`配置来源：${args['selected-config']}；${selected.baseline_case_config}；${nerPath}；${casePath}；${basePath}。`;

const candidate=path.join(build,'candidate.pptx');
const finalPath=path.join(finalDir,'mmBERT模型架构图_20261012.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
const skill=args['skill-dir'];
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
await finalizePresentation({workspaceDir:run,candidatePath:candidate,finalPath,pythonExecutable:args['runtime-python'],integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','15240000,8572500','--validate-heading-fit'],explicitTotalSlideCount:1,fontPolicy:{basis:'reference',families:['Microsoft YaHei'],referencePath:args.source,referenceSha256:await hash(args.source)},verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
const finished=await PresentationFile.importPptx(await FileBlob.load(finalPath));
await fs.writeFile(path.join(finalDir,'模型架构图.png'),new Uint8Array(await (await finished.export({slide:finished.slides.items[0],format:'png',scale:1})).arrayBuffer()));
await fs.writeFile(path.join(build,'final.layout.json'),await (await finished.slides.items[0].export({format:'layout'})).text());
const sources=[args.source,args['selected-config'],selected.baseline_case_config,nerPath,casePath,basePath,...['modeling/schema_multitask.py','modeling/evidence_fusion.py','training/schema_experiment.py','training/hybrid_experiment.py','training/modular_evaluation.py','training/error_driven_inference.py','training/error_driven_experiment.py'].map(v=>path.join(root,'modernbert_ml_backend',v)),path.join(root,'emr_annotation/evaluation/explicit_evidence_binding.py')];
const sourceHashes=Object.fromEntries(await Promise.all(sources.map(async file=>[file,await hash(file)])));
await fs.writeFile(path.join(run,'presentation_manifest.json'),JSON.stringify({batch_id:'model_architecture_20261012_v001',stage:'delivery',run_id:path.basename(run),created_at:new Date().toISOString(),inputs:sourceHashes,code_commit:execFileSync('git',['rev-parse','HEAD'],{cwd:root,encoding:'utf8'}).trim(),working_tree:execFileSync('git',['status','--porcelain'],{cwd:root,encoding:'utf8'}),parameters:args,selected_components:{entity:path.basename(selected.base_extractor),case:path.basename(modular.neural_path),case_extractor:path.basename(caseCfg.extractor_path),case_branch:modular.selected_case},script_sha256:await hash(new URL(import.meta.url)),output_sha256:await hash(finalPath),slide_count:1,rendered_from_final:true,visual_review:false,native_powerpoint_checked:false,model_training_run:false,model_weights_loaded:false,validation_receipt:'.build/validation.json'},null,2));
console.log(JSON.stringify({finalPath,preview:path.join(finalDir,'模型架构图.png')}));
