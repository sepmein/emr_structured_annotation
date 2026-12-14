"""Train a document adapter on independent, frozen pre-batch mmBERT features."""
from pathlib import Path
import subprocess
import torch
from torch.nn import functional as F
from training.hybrid_experiment import (read, load_extractor, prediction_inputs, predict,
                                        feature_tensors, fusion_contract)
from modeling.case_adapter import CaseAdapter
from emr_annotation.training_data.schema_multitask import sha256, write_json
from emr_annotation.evaluation.case_classification import case_metrics

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT/'output/second_batch_20261201'
BASE = ROOT/'output/schema_training_trial_20261011_v001/training/run_normalized_context_001_extractor_8192'
OPTIONS = ['目标病例信号','待专业复核','非目标','信息不足']
MODES = ('cls','attention','hierarchy','fusion','combined')


def extract_batch(rows, extractor, device):
    model, tokenizer, args, cfg = extractor
    model.include_case_blocks = True
    predictions, _ = predict(model,prediction_inputs(rows),tokenizer,args,device)
    _, evidence, _ = feature_tensors(predictions,cfg['schema'],guide_cues=True)
    return [(p['case_blocks'],v) for p,v in zip(predictions,evidence)]


def features(rows, extractor, device):
    data = []
    for i in range(0,len(rows),16):
        data.extend(extract_batch(rows[i:i+16],extractor,device))
        if i % 160 == 0:
            print('features',i,len(rows),flush=True)
    return data


def pack(items, device):
    blocks, owners, starts, documents, evidence = [], [], [], [], []
    for j,(windows,vector) in enumerate(items):
        for window in windows:
            starts.append(len(owners))
            owners.extend([len(documents)]*len(window))
            blocks.append(window)
            documents.append(j)
        evidence.append(vector)
    return tuple(v.to(device) for v in (torch.cat(blocks),torch.tensor(owners),
                 torch.tensor(starts),torch.tensor(documents),torch.stack(evidence)))


def targets(rows, device):
    return torch.tensor([OPTIONS.index(r['case_decision']) for r in rows],device=device)


def score(y, logits):
    return case_metrics(y.tolist(),logits.argmax(1).tolist(),OPTIONS)


def normalize(batch, mu, sd):
    return (*batch[:-1], ((batch[-1]-mu)/sd).clamp(-5,5))


def validation_score(y, logits, split):
    if split is None:
        return score(y,logits)
    gpt = score(y[:split],logits[:split])
    human = score(y[split:],logits[split:])
    return dict(gpt=gpt,human=human,macro_f1=(gpt['macro_f1']+human['macro_f1'])/2)


def fit(train, valid, rows, val_y, mode, device, epochs, split=None):
    torch.manual_seed(42)
    y = targets(rows,device)
    weights = torch.tensor([r.get('sample_weight',1.) for r in rows],device=device)
    counts = torch.bincount(y,weights=weights,minlength=4)
    weights = weights * (counts.sum()/(4*counts.clamp_min(1))).sqrt().clamp(.5,3)[y]
    kwargs = dict(width=train[0][0][0].shape[1],evidence=train[0][1].numel(),mode=mode)
    model = CaseAdapter(**kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    evidence = torch.stack([r[1] for r in train]).to(device)
    mu, sd = evidence.mean(0), evidence.std(0).clamp_min(.05)
    validation = normalize(valid,mu,sd)
    best, history = -1, []
    for epoch in range(1,epochs+1):
        model.train()
        for idx in torch.randperm(len(rows)).split(32):
            batch = pack([train[i] for i in idx.tolist()],device)
            logits = model(normalize(batch,mu,sd))
            loss = (F.cross_entropy(logits,y[idx],reduction='none')*weights[idx]).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            result = validation_score(val_y,model(validation),split)
        history.append(result['macro_f1'])
        if history[-1] > best:
            best = history[-1]
            chosen = dict(epoch=epoch,metrics=result)
            checkpoint = dict(kwargs=kwargs,state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                              mu=mu.cpu(),sd=sd.cpu())
    chosen['history'] = history
    print(mode,chosen['epoch'],best,flush=True)
    return chosen,checkpoint


def restore(path,device):
    saved = torch.load(path,map_location=device,weights_only=True)
    model = CaseAdapter(**saved['kwargs']).to(device)
    model.load_state_dict(saved['state'],strict=True)
    return model.eval(),saved['mu'],saved['sd']


@torch.no_grad()
def infer(batch, restored, temperature=1.):
    model,mu,sd = restored
    return model(normalize(batch,mu,sd))/temperature


def train(data, out, epochs=15):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    audit = read(data/'audit.json')
    if any(sha256(data/k)!=h for k,h in audit['outputs'].items()):
        raise ValueError('Prepared data changed')
    cfg = read(BASE/'model_config.json')
    if cfg['schema']!=read(data/'schema.json') or cfg['schema']['fields']['case_decision']['options']!=OPTIONS:
        raise ValueError('Schema mismatch')
    report = dict(stage='training',run_id=out.name,base=str(BASE),data=str(data),epochs=epochs,
        seed=42,batch_size=32,lr=.001,weight_decay=.02,device=str(device),torch=str(torch.__version__),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        dirty=subprocess.check_output(['git','status','--short'],text=True),
        inputs={str(p):sha256(p) for p in [BASE/'best_weights.pt',BASE/'model_config.json',
                data/'audit.json',Path(__file__),ROOT/'modernbert_ml_backend/modeling/case_adapter.py',
                ROOT/'modernbert_ml_backend/training/schema_experiment.py']},
        selection='validation macro F1, earlier epoch on ties, test previously inspected in prior run',
        reference='GPT pseudo labels; screening cases train only',validation={})
    write_json(out/'receipt.json',report)
    write_json(out/'contract.json',fusion_contract(cfg['schema'],guide_cues=True))
    extractor = load_extractor(BASE,device)
    rows, val = [read(data/(k+'.json')) for k in ('train','validation')]
    split = None
    if 'human_validation.json' in audit['outputs']:
        split = len(val)
        val += read(data/'human_validation.json')
        report.update(reference='October human decisions and December GPT labels, weak screening training only',
                      selection='Mean of separate human and GPT validation macro F1, earlier epoch on ties',
                      limitation='Frozen extractor previously trained on October training cases. Historical test sets.')
    train_data = features(rows,extractor,device)
    valid = pack(features(val,extractor,device),device)
    val_y = targets(val,device)
    # Match the architecture and remove only the added weak labels for a control.
    original = [i for i,r in enumerate(rows) if r['reference_status']=='gpt_pseudo_label']
    control,_ = fit([train_data[i] for i in original],valid,[rows[i] for i in original],
                    val_y,'combined',device,epochs,split)
    report['gpt_only_combined_validation'] = control
    for mode in MODES:
        result,checkpoint = fit(train_data,valid,rows,val_y,mode,device,epochs,split)
        report['validation'][mode] = result
        torch.save(checkpoint,out/(mode+'.pt'))
        write_json(out/'receipt.json',report)
    selected = max(MODES,key=lambda m:report['validation'][m]['metrics']['macro_f1'])
    restored = restore(out/(selected+'.pt'),device)
    logits = infer(valid,restored)
    if validation_score(val_y,logits,split)!=report['validation'][selected]['metrics']:
        raise ValueError('Reload disagreement')
    grid = [.5,.75,1.,1.25,1.5,2.,3.,4.]
    temperature = min(grid,key=lambda t:float(F.cross_entropy(logits/t,val_y)))
    report.update(selected=selected,temperature=temperature,reloaded=True,
                  weights={m:sha256(out/(m+'.pt')) for m in MODES})
    write_json(out/'receipt.json',report)
    test = read(data/'test.json')
    batch = pack(features(test,extractor,device),device)
    pred = infer(batch,restored,temperature)
    y = targets(test,device)
    report['test'] = score(y,pred)
    report['test_nll'] = float(F.cross_entropy(pred,y))
    write_json(out/'test_predictions.json',serialize(test,pred))
    report['predictions_sha256'] = sha256(out/'test_predictions.json')
    if split is not None:
        baseline = BATCH/'training/adapter_002'
        previous = read(baseline/'receipt.json')
        mode = previous['selected']
        path = baseline/(mode+'.pt')
        if sha256(path)!=previous['weights'][mode] or previous['inputs'][str(BASE/'best_weights.pt')]!=report['inputs'][str(BASE/'best_weights.pt')]:
            raise ValueError('Comparison weights changed')
        old = restore(path,device)
        report['baseline'] = dict(path=str(path),sha256=sha256(path),
            test=score(y,infer(batch,old,previous['temperature'])))
        human = read(data/'human_test.json')
        human_batch = pack(features(human,extractor,device),device)
        reference = targets(human,device)
        result = infer(human_batch,restored,temperature)
        report['human_test'] = score(reference,result)
        report['baseline']['human_test'] = score(reference,infer(human_batch,old,previous['temperature']))
        write_json(out/'human_test_predictions.json',serialize(human,result))
        report['human_predictions_sha256'] = sha256(out/'human_test_predictions.json')
    write_json(out/'receipt.json',report)
    print('completed',selected,report['test'],flush=True)


def evaluate_joint(data, run, out):
    from training.schema_experiment import evaluate
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    receipt = read(run/'experiment_receipt.json')
    if receipt['status']!='completed_validation_only' or sha256(data/'test.json')!=receipt['inputs']['test.json']:
        raise ValueError('Incomplete run or changed test data')
    out.mkdir(parents=True,exist_ok=False)
    rows = read(data/'test.json')
    report = dict(stage='evaluation',run_id=out.name,reference='Previously inspected GPT test split',
                  data=str(data),run=str(run),test_sha256=sha256(data/'test.json'),
                  training_receipt=sha256(run/'experiment_receipt.json'),models={})
    for key,path in [('joint',run),('case',run/'best_case')]:
        model,tok,args,cfg = load_extractor(path,device)
        model.include_document_embedding = False
        predictions,_ = predict(model,prediction_inputs(rows),tok,args,device)
        metrics = evaluate(rows,predictions,cfg['schema'])
        write_json(out/(key+'_metrics.json'),metrics)
        report['models'][key] = dict(case=metrics['case'],weights=sha256(path/'best_weights.pt'),
            entity_f1=metrics['entities']['runs']['before']['overall']['micro']['f1'])
        if 'human_test.json' in receipt['inputs'] and key=='joint':
            if sha256(data/'human_test.json')!=receipt['inputs']['human_test.json']:
                raise ValueError('Changed human test')
            report['reference'] = 'Historical GPT and human tests scored separately'
            human = read(data/'human_test.json')
            for name,source in [('merged',run),('previous',BATCH/'training/screened_001')]:
                if source!=run:
                    del model
                    model,tok,args,cfg = load_extractor(source,device)
                pred,_ = predict(model,prediction_inputs(human),tok,args,device)
                result = evaluate(human,pred,cfg['schema'])
                write_json(out/(name+'_human_metrics.json'),result)
                report[name+'_human'] = dict(weights=sha256(source/'best_weights.pt'),
                    entity_f1=result['entities']['runs']['before']['overall']['micro']['f1'])
        write_json(out/'report.json',report)
        del model


def serialize(rows, logits):
    return [dict(task_id=r['task_id'],case_decision=OPTIONS[int(p.argmax())],
                 probabilities=dict(zip(OPTIONS,p.tolist())),entropy=float(torch.special.entr(p).sum()),
                 review_flag=bool(p.max()<.6)) for r,p in zip(rows,logits.softmax(1))]


def classify(directory, tasks, output):
    if output.exists():
        raise FileExistsError(output)
    cfg = read(directory/'receipt.json')
    checkpoint = directory/(cfg['selected']+'.pt')
    if sha256(checkpoint)!=cfg['weights'][cfg['selected']] or sha256(BASE/'best_weights.pt')!=cfg['inputs'][str(BASE/'best_weights.pt')]:
        raise ValueError('Weight hash mismatch')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    extractor = load_extractor(BASE,device)
    model = restore(checkpoint,device)
    rows = read(tasks)
    predictions = []
    for i in range(0,len(rows),16):
        part = rows[i:i+16]
        batch = pack(extract_batch(part,extractor,device),device)
        predictions.extend(serialize(part,infer(batch,model,cfg['temperature'])))
    write_json(output,predictions)
