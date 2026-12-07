/** Update the training page and join it with the current architecture slide. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {FileBlob, Presentation, PresentationFile} from '@oai/artifact-tool';

const args={};for(let i=2;i<process.argv.length;i+=2)args[process.argv[i].slice(2)]=process.argv[i+1];
for(const k of ['source','architecture','selected-config','workspace','source-tree','skill-dir','runtime-python'])if(!args[k])throw Error('Missing --'+k);
const run=path.resolve(args.workspace),build=path.join(run,'.build'),finalDir=path.join(run,'final');
const read=async f=>JSON.parse(await fs.readFile(f,'utf8'));
const hash=async f=>createHash('sha256').update(await fs.readFile(f)).digest('hex');
const selection=await read(args['selected-config']);
const modular=await read(selection.baseline_case_config);
const entityReceiptPath=path.join(selection.base_extractor,'experiment_receipt.json');
const fusionReceiptPath=path.join(modular.neural_path,'experiment_receipt.json');
const entity=await read(entityReceiptPath),fusion=await read(fusionReceiptPath);
const ep=entity.parameters,fp=fusion.parameters;
if(ep.selection_metric!=='ner'||modular.selected_case.branch!=='fusion')throw Error('Selected training policies differ');
const last=ep.encoder_layers,first=entity.encoder_training.total_layers-last;
await fs.mkdir(build,{recursive:true});await fs.mkdir(finalDir,{recursive:true});
const original=await PresentationFile.importPptx(await FileBlob.load(args.source));
const architecture=await PresentationFile.importPptx(await FileBlob.load(args.architecture));
await fs.writeFile(path.join(build,'original-training.png'),new Uint8Array(await (await original.export({slide:original.slides.items[1],format:'png',scale:1})).arrayBuffer()));
await fs.writeFile(path.join(build,'original-layout.ndjson'),(await original.inspect({kind:'layout',maxChars:20000})).ndjson);
const proto=original.toProto(),archProto=architecture.toProto();
if(!proto.layouts.some(l=>l.id===archProto.slides[0].useLayoutId))throw Error('Architecture layout incompatible');
proto.slides[0]=archProto.slides[0];proto.slides[0].index=0;
const p=Presentation.load(proto),s=p.slides.items[1];
if(s.frame.width!==1600||s.frame.height!==900)throw Error('Unexpected source dimensions');
const C={ink:'#172B43',muted:'#54677C',blue:'#245C91',green:'#317268',orange:'#B76A23',line:'#71849A'};
function edit(name,value,size,color,bold){
  const q=s.shapes.items.find(v=>v.name===name);if(!q)throw Error('Missing source object '+name);
  q.text=value;
  if(size)q.text.style={typeface:'Microsoft YaHei',fontSize:size,color:color||C.ink,bold:!!bold,alignment:name.includes('training-')||name==='joint-loss'||name.includes('weights')||name.includes('adapter')?'center':'left',verticalAlignment:'middle',autoFit:'none',insets:name.includes('training-')||name==='joint-loss'||name.includes('weights')||name.includes('adapter')?8:0};
  return q;
}
edit('title','mmBERT 分阶段训练与验证选模');
edit('subtitle','实体抽取器与病例融合头分别训练，真实验证决定权重、阈值和组件组合');
edit('footer','当前选用组件的训练说明   2026-10-12     2 / 2',17,C.muted);
edit('step1','01  冻结参考与患者划分',24,C.muted,true);
edit('step2','02  实体抽取器微调',24,C.muted,true);
edit('step3','03  病例融合头训练',24,C.muted,true);
edit('step4','04  验证选模与校准',24,C.muted,true);
const data=edit('training-supervision','真实训练128例＋合成1000条\n按患者划分，保留人工参考\n验证27例，开发测试27例',23);
const encoder=edit('training-encoder',`mmBERT 后${last}层＋任务头\n跨度、边界、9属性与关系\n直接病例头共同学习`,23);
const heads=edit('training-heads','冻结病例专用抽取器\n预测文本＋结构证据\n训练投影、门控与分类头',23);
const selected=edit('joint-loss','实体验证F1选轮次与阈值\n病例验证macro F1选分支\n局部候选头另训、原文校准',23);
edit('LoRA-section','实体抽取器的监督与参数更新',31,C.blue,true);
const equation=edit('lora-equation','L抽取 = L跨度 + 0.15 ΣL属性 + 0.25 ΣL边界\n            + 0.5 L关系 + 0.5 L病例',27,C.blue,true);
equation.position={left:70,top:501,width:770,height:81};
edit('frozen-base-weights',`冻结Embedding与前${first}层\n微调后${last}层与任务头`,23);
edit('trainable-adapter','AdamW 分组学习率\n编码器3×10⁻⁶，任务头1×10⁻⁴',23);
edit('lora-config',`有效批量${ep.batch_size*ep.accumulation}，预热后余弦衰减\n真实／合成损失权重${ep.real_weight}／${ep.synthetic_weight}，难负例权重${ep.negative_weight}`,23,C.muted);
edit('optimization-section','融合训练与实际选模',31,C.orange,true);
const details=edit('optimization-body','冻结独立抽取器，特征来自预测\n文本、证据、融合三分支共同训练\n病例交叉熵＋0.25症候群＋0.25检出\n融合器学习率5×10⁻⁴，真实／合成5／0.2',23);
details.position={left:920,top:504,width:610,height:140};
edit('validation-body',`实体：第${entity.best_epoch}轮，阈值${entity.selected_entity_threshold}\n病例：融合分支，第${fusion.best_epochs.fusion}轮\n重新加载基础、增量权重及独立任务头`,24);
edit('scope-note','损失式为单窗口示意，仅对有效标注计算；已用测试批次作开发诊断，独立验收需新真实批次',19,C.muted);
// Remove the old unified-gradient feedback, which no longer matches separate training.
const snap=await p.inspect({select:'$.slides[1].elements[*]',include:['id','kind','text']});
const oldLabel=s.shapes.items.find(v=>v.name==='backprop-label');
p.delete(snap.records.filter(r=>!r.text||r.text===String(oldLabel.text)).map(r=>r.id));
function link(a,b){s.shapes.connect(a,b,{kind:'straight',fromSide:'right',toSide:'left',line:{fill:C.line,width:2},tail:{type:'triangle',width:'sm',length:'sm'}});}
link(data,encoder);link(heads,selected);
const separation=s.shapes.add({geometry:'textbox',name:'independent-components',position:{left:750,top:263,width:50,height:61},fill:'none',line:{fill:'none',width:0}});
separation.text='分别\n训练';separation.text.style={typeface:'Microsoft YaHei',fontSize:17,color:C.muted,alignment:'center',verticalAlignment:'middle',autoFit:'none',insets:0};

// Speaking notes are intentionally written as an approachable narration.
p.slides.items[0].speakerNotes.text=`这张图讲的是，我们怎样把一段病历变成能够检查和复核的结构化信息。可以先看左边，再看中间和右边，最后看下面的病例判断。\n\n`+
`先看左边。模型会把病历切成较小的文字片段，这些片段叫token。当前每次处理384个token，相邻两段重叠96个token。这样较长的病历也能分段读完，交界处的信息还有机会在下一段被读到。token和汉字并不是一一对应的。\n\n`+
`接着，mmBERT让每个文字片段结合上下文来理解。比如“发热”和“无发热”都有“发热”两个字，但意思不同。编码器的作用，就是把这类上下文差别反映到数字表示里。图里的注意力和前馈网络重复运行多层，让模型逐步形成更充分的文本表示。\n\n`+
`看中间。现在的实体识别方法，会直接寻找一段文字从哪里开始、到哪里结束，以及它属于哪种实体。例如，把“38.5℃”这一整段识别出来。跨度就是这段文字的范围。模型给不同范围打分，留下分数达到阈值的候选，再修正起止字符位置。当前最大候选跨度是48个token，阈值是通过验证数据选出的0.9。\n\n`+
`看右边。找到实体后，我们还需要知道它在病历里是什么意思。9个属性头分别判断存在状态、时间、病程、条件、假设、主体，以及检测结果、标本和检测方法。每个实体只填写适用的字段。例如“无发热”可以识别出发热实体，同时把存在状态判断为明确不存在。\n\n`+
`关系头再判断两个实体有没有联系，例如体温和对应数值之间的测量关系。这里还会检查关系两端的实体类型是否合适。输出是供复核的关系候选。跨段合并之后，我们再用局部候选补全和原文约束处理部分漏标与误报，并把检测阳性、阴性尽量绑定到同一条检测记录。补出来的实体也可能还缺少完整属性或关系。\n\n`+
`最后看下面的病例判断。它使用自己已经训练好的抽取器，分别形成文本信息和结构化证据。门控融合可以理解为：模型根据这份病历，学习两路信息分别该占多大比重，再综合判断。最终输出目标病例信号、待专业复核、非目标或信息不足，还给出症候群和病原检出的辅助线索。\n\n`+
`这里有一点要交代清楚：上面的最新实体纠错，目前还没有送回下面的病例分支重新训练。两部分有各自的权重。这张图展示的是当前离线选用的组合方案。病原检出是辅助线索，是否构成致病原因仍需要专业判断。\n\n`+
`来源：modeling/schema_multitask.py、modeling/evidence_fusion.py、training/schema_experiment.py、training/hybrid_experiment.py、training/modular_evaluation.py、training/error_driven_inference.py。具体配置路径及哈希见运行清单。`;
s.speakerNotes.text=`这一页回答的是：模型怎样从标注数据里学习，以及我们怎样决定保留哪一个版本。可以把整个过程理解为，先学习找出病历中的信息，再学习把这些信息组合成病例判断。\n\n`+
`首先准备数据。人工确认的病历按照患者分成训练、验证和测试几组，让同一患者的记录留在同一组。训练组有128例真实病例，并加入1000条规则生成的合成样本。合成样本用来补充不同表达和场景，不能当作新收集的真实病例。验证和开发测试各27例真实病例。\n\n`+
`先看实体抽取器。训练时，我们告诉模型正确实体在哪里、属于什么类型，以及已经标出的属性、关系和病例类别。模型先做预测，再拿预测与参考答案比较。图中的损失，就是对预测错误的数字化描述。训练会根据这些错误，逐步调整模型参数。\n\n`+
`损失式里的几项，对应不同任务：跨度损失帮助模型找准实体范围，属性损失帮助它理解实体状态，边界损失帮助它把字的位置框准，关系损失帮助它连接实体，病例损失帮助直接病例头学习分类。前面的系数表示各项对总误差的贡献。这个式子是单个窗口的简化说明，实际计算还包括样本权重和窗口权重。没有明确标注的属性不会自动当作阴性。真实关系中没有标出的实体对，也不会直接当作无关系。\n\n`+
`现在选用的实体抽取器，保留前10层和文字嵌入的参数，调整后12层以及任务头。这相当于保留模型前面的基础阅读能力，再让后面的部分适应我们的病历任务。这一轮采用分层微调。图中两组学习率表示，编码器每次改动较小，新增任务头的改动可以更大。\n\n`+
`一个更新步骤会累积8个窗口的梯度。开始时先预热，再逐步降低学习率，使训练较平稳。真实和合成样本的损失权重分别是5和0.1，表示这一步对真实样本更重视。这些是单个样本的损失权重，不能直接读成整个数据集的比例。\n\n`+
`再看病例融合头。这部分使用自己的专用抽取器。先固定抽取器，生成文本信息和预测出的结构化证据，然后只训练两路投影、门控和分类部分。可以把门控理解成一个会学习的调节器：当文字信息更有帮助时，多参考文字；当结构证据更有帮助时，多参考证据。融合训练的误差不会回传去更新这个专用抽取器。\n\n`+
`融合器同时训练文本、证据和融合三条分支。它主要学习病例四分类，也利用症候群和病原检出辅助信号。病原检出中不知道的槽位会跳过，不拿它们当作阴性。当前训练特征来自抽取器对训练记录的预测，还没有做按患者的折外抽取；辅助标签主要由人工标注派生，也不能等同独立专家诊断。\n\n`+
`最后是选模。我们用真实验证数据来选训练轮次和阈值。实体看严格匹配的F1，也就是实体范围和类型都要对。病例看macro F1，它会分别计算四个类别的表现再取平均，避免只看数量最多的类别。当前实体保留第4轮、阈值0.9，病例保留融合分支的第38轮。局部候选补全头另外训练，再依据验证结果决定是否采用原文校准。\n\n`+
`选好以后，还要重新加载基础权重、训练更新和独立任务头，检查同一输入能否得到一致的输出。我们已经使用这批测试病例进行开发诊断，因此最终证明模型在新病例上是否可靠，还需要新的真实批次。\n\n`+
`来源：training/schema_experiment.py、training/hybrid_experiment.py、modeling/schema_multitask.py、training/error_driven_experiment.py、training/evidence_calibration.py。训练参数依据run_refined_002与run_hierarchical_001的experiment_receipt.json，选择依据run_modular_002/model_config.json。`;

const candidate=path.join(build,'candidate.pptx'),finalPath=path.join(finalDir,'mmBERT模型架构与训练原理_20261012.pptx');
await (await PresentationFile.exportPptx(p)).save(candidate);
const {finalizePresentation}=await import(pathToFileURL(path.join(args['skill-dir'],'container_tools/artifact_tool_utils.mjs')).href);
await finalizePresentation({workspaceDir:run,candidatePath:candidate,finalPath,pythonExecutable:args['runtime-python'],integrityValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(args['skill-dir'],'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','15240000,8572500','--validate-heading-fit'],explicitTotalSlideCount:2,fontPolicy:{basis:'reference',families:['Microsoft YaHei'],referencePath:args.source,referenceSha256:await hash(args.source)},verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
const final=await PresentationFile.importPptx(await FileBlob.load(finalPath));
for(let i=0;i<2;i++)await fs.writeFile(path.join(finalDir,`slide-${i+1}.png`),new Uint8Array(await (await final.export({slide:final.slides.items[i],format:'png',scale:1})).arrayBuffer()));
await fs.writeFile(path.join(build,'schema_snapshot.json'),JSON.stringify(selection.schema,null,2));
await fs.writeFile(path.join(build,'speaker_notes.txt'),final.slides.items.map((v,i)=>`第${i+1}页\n${v.speakerNotes.text}`).join('\n\n'));
const sourceFiles=[args.source,args.architecture,args['selected-config'],selection.baseline_case_config,entityReceiptPath,fusionReceiptPath,...['training/schema_experiment.py','training/hybrid_experiment.py','modeling/schema_multitask.py','training/error_driven_experiment.py','training/evidence_calibration.py'].map(v=>path.join(args['source-tree'],'modernbert_ml_backend',v)),path.join(args['source-tree'],'documentation/model_training/human-reviewed-hybrid.md')];
const inputs=Object.fromEntries(await Promise.all(sourceFiles.map(async v=>[v,await hash(v)])));
await fs.writeFile(path.join(run,'presentation_manifest.json'),JSON.stringify({batch_id:'model_architecture_20261012_v001',stage:'delivery',run_id:path.basename(run),created_at:new Date().toISOString(),inputs,parameters:args,code_commit:execFileSync('git',['rev-parse','HEAD'],{cwd:args['source-tree'],encoding:'utf8'}).trim(),working_tree:execFileSync('git',['status','--porcelain'],{cwd:args['source-tree'],encoding:'utf8'}),script_sha256:await hash(new URL(import.meta.url)),schema_snapshot_sha256:await hash(path.join(build,'schema_snapshot.json')),output_sha256:await hash(finalPath),slide_count:2,notes_policy:'Plain Chinese narration on both slides; model facts preserved',rendered_from_final:true,visual_review:false,native_powerpoint_checked:false,model_weights_loaded:false,model_training_run:false,validation_receipt:'.build/validation.json'},null,2));
console.log(JSON.stringify({finalPath}));
