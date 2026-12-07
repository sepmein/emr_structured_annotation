"""Frozen encoder pooling ablation; supervised preprocessing is fitted within folds."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel,AutoTokenizer

from training.small_case_experiment import fit_transformer,transform,probabilities,serial
from training.hybrid_experiment import read,case_metrics
from emr_annotation.evaluation.clinical_evidence import project_case_cues,CASE_CUE_NAMES
from emr_annotation.training_data.schema_multitask import sha256,write_json

ROOT=Path(__file__).resolve().parents[2]


@torch.inference_mode()
def encode_rows(rows,model,tokenizer,device):
    cls=[];mean=[];timings=[]
    for row in rows:
        started=time.perf_counter()
        encoded=tokenizer(row['text'],max_length=8192,truncation=True,stride=96,
            return_overflowing_tokens=True,return_offsets_mapping=True)
        pooled=[];total=None;count=0
        for index,(ids,offsets) in enumerate(zip(encoded['input_ids'],encoded['offset_mapping'])):
            inputs=torch.tensor([ids],device=device)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                hidden=model(input_ids=inputs,attention_mask=torch.ones_like(inputs)).last_hidden_state[0]
            pooled.append(hidden[0].float())
            positions=[i for i,(a,b) in enumerate(offsets) if b>a]
            # Assign each token once, using its first window occurrence.
            if index:positions=positions[96:]
            if positions:
                value=hidden[positions].float().sum(0)
                total=value if total is None else total+value
                count+=len(positions)
        if not count:raise ValueError('Document has no content tokens')
        cls.append(torch.stack(pooled).mean(0).cpu().numpy())
        mean.append((total/count).cpu().numpy())
        if device.type=='cuda':torch.cuda.synchronize()
        timings.append(dict(task_id=row['task_id'],windows=len(pooled),content_tokens=count,
                            milliseconds=(time.perf_counter()-started)*1000))
    return dict(cls=np.stack(cls),mean=np.stack(mean)),timings


def features(embeddings,rows,kind):
    key=kind.split('_')[0]
    matrix=embeddings[key]
    if kind.endswith('_cues'):
        matrix=np.concatenate([matrix,np.asarray([project_case_cues(r['text']) for r in rows],dtype=np.float32)],axis=1)
    return dict(embedding=matrix)


def fit(features_train,targets,indices,c):
    prep=fit_transformer(features_train,'embedding',indices)
    estimator=LogisticRegression(C=c,class_weight='balanced',max_iter=2000,solver='lbfgs',random_state=42)
    estimator.fit(transform(prep,features_train)[indices],targets[indices])
    return dict(preprocessor=prep,model=estimator)


def run(args):
    out=args.output_dir;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    schema=read(args.data_dir/'schema.json');options=schema['fields']['case_decision']['options']
    rows={n:read(args.data_dir/(n+'.json')) for n in ('train','validation')}
    rows['train']=[r for r in rows['train'] if not r.get('synthetic')]
    if any(r.get('synthetic') for r in rows['validation']):raise ValueError('Real validation required')
    receipt=dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),
        selection='Mean of train patient 3-fold OOF macro F1 and real validation macro F1; test loaded only after seal',
        encoder_supervision='Original pretrained mmBERT, fully frozen; no reference-label encoder fine-tuning. Fold-independent embeddings.',
        train_cases=len(rows['train']),synthetic_used_by_case_head=False,max_length=8192,stride=96,
        input_contract='Encoder only consumes text. Patient IDs only for grouping; labels only for fitting and scoring.',
        pooling='BOS: equal window average. Mean: average content tokens, remove specials and overlapping tokens after first occurrence.',
        inputs={str(p.resolve()):sha256(p) for p in [args.data_dir/'train.json',args.data_dir/'validation.json',args.data_dir/'schema.json']},
        base_model_files={p.name:sha256(p) for p in args.base_model.glob('*') if p.is_file()},
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        code_files={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/'modernbert_ml_backend/training/small_case_experiment.py']})
    write_json(out/'experiment_receipt.json',receipt)
    try:
        model=AutoModel.from_pretrained(args.base_model,local_files_only=True).to(device).eval()
        for parameter in model.parameters():parameter.requires_grad=False
        tokenizer=AutoTokenizer.from_pretrained(args.base_model,local_files_only=True)
        embedded={}
        for split in rows:
            embedded[split],timings=encode_rows(rows[split],model,tokenizer,device)
            np.savez_compressed(out/(split+'_embeddings.npz'),**embedded[split])
            write_json(out/(split+'_timings.json'),timings)
        y={n:np.asarray([options.index(r['case_decision']) for r in rs]) for n,rs in rows.items()}
        groups=np.asarray([r['patient_id'] for r in rows['train']])
        folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(np.zeros(len(groups)),y['train'],groups))
        write_json(out/'patient_folds.json',[dict(train_ids=[rows['train'][int(i)]['task_id'] for i in a],
            holdout_ids=[rows['train'][int(i)]['task_id'] for i in b],patient_overlap=bool(set(groups[a])&set(groups[b]))) for a,b in folds])
        best=None;best_bundle=None;candidates=[]
        for kind in ('cls','mean','cls_cues','mean_cues'):
            a=features(embedded['train'],rows['train'],kind);b=features(embedded['validation'],rows['validation'],kind)
            for c in (.1,.3,1.,3.):
                oof=np.zeros((len(rows['train']),4))
                for train,holdout in folds:
                    bundle=fit(a,y['train'],train,c)
                    oof[holdout]=probabilities(bundle,dict(embedding=a['embedding'][holdout]),options)
                oof_metric=case_metrics(y['train'].tolist(),oof.argmax(1).tolist(),options)
                bundle=fit(a,y['train'],np.arange(len(rows['train'])),c)
                validation=probabilities(bundle,b,options)
                val_metric=case_metrics(y['validation'].tolist(),validation.argmax(1).tolist(),options)
                score=(oof_metric['macro_f1']+val_metric['macro_f1'])/2
                item=dict(kind=kind,C=c,score=score,oof=oof_metric,validation=val_metric)
                candidates.append(item)
                print('POOL_CASE',kind,c,'OOF',round(oof_metric['macro_f1'],4),'VAL',round(val_metric['macro_f1'],4),flush=True)
                if best is None or score>best['score']+1e-9:
                    best=item;best_bundle=bundle
                    write_json(out/'selected_oof_predictions.json',serial(rows['train'],oof,options))
        joblib.dump(best_bundle,out/'case_head.joblib',compress=3)
        config=dict(format='mmbert_frozen_pool_case_v1',schema=schema,base_model=str(args.base_model.resolve()),
            max_length=8192,stride=96,selected=best,checkpoint_sha256=sha256(out/'case_head.joblib'),
            cue_names=CASE_CUE_NAMES if best['kind'].endswith('_cues') else [],selected_before_test=True)
        write_json(out/'model_config.json',config);write_json(out/'validation_candidates.json',candidates)
        restored=joblib.load(out/'case_head.joblib')
        val_features=features(embedded['validation'],rows['validation'],best['kind'])
        first=probabilities(best_bundle,val_features,options);second=probabilities(restored,val_features,options)
        if not np.array_equal(first,second):raise ValueError('Pooling case head reload changed probabilities')
        write_json(out/'validation_predictions.json',serial(rows['validation'],second,options))
        receipt['selection_sha256_before_test']=sha256(out/'model_config.json')
        # Development diagnosis only; no test decision affects the chosen head.
        test=read(args.data_dir/'test.json')
        test_embedding,timings=encode_rows(test,model,tokenizer,device)
        matrix=features(test_embedding,test,best['kind'])
        probs=probabilities(restored,matrix,options)
        metric=case_metrics([options.index(r['case_decision']) for r in test],probs.argmax(1).tolist(),options)
        write_json(out/'test_predictions.json',serial(test,probs,options));write_json(out/'test_metrics.json',metric)
        write_json(out/'test_timings.json',timings)
        receipt.update(status='completed',finished_at=datetime.now(timezone.utc).isoformat(),selected=best,
            test=metric,reload_probabilities_exact=True,test_reference_scope='Previously used development test; not external acceptance',
            outputs={p.name:sha256(p) for p in out.iterdir() if p.is_file() and p.name!='experiment_receipt.json'})
        write_json(out/'experiment_receipt.json',receipt)
        print('POOLED_CASE_COMPLETED',out,'VAL',best['validation']['macro_f1'],'TEST',metric['macro_f1'],flush=True)
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,error=str(exc));write_json(out/'experiment_receipt.json',receipt);raise
