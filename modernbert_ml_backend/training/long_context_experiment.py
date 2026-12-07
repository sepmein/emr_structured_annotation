"""Matched long-context training; test is an already-used development diagnostic."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer

from modeling.schema_multitask import SchemaMultitaskModel, load_schema_checkpoint, unfreeze_encoder_tail
from modeling.evidence_fusion import EvidenceFusionModel
from training.schema_experiment import make_windows, collate, training_loss, predict, evaluate, run
from training.hybrid_experiment import (read, load_extractor, prediction_inputs, run_fusion,
                                       feature_tensors, metrics, supervision, serialize_predictions)
from emr_annotation.training_data.schema_multitask import sha256, write_json
from emr_annotation.evaluation.pathogen_attribute_audit import audit as detection_audit
from emr_annotation.evaluation.model_error_audit import inspect, render
from emr_annotation.evaluation.case_classification import case_metrics

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(timezone.utc).isoformat()


def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def verify_span_equivalence():
    """Actual tensor/gradient comparison, including invalid tail score semantics."""
    torch.manual_seed(7)
    model = SchemaMultitaskModel.__new__(SchemaMultitaskModel)
    nn.Module.__init__(model)
    model.schema = {'labels': ['a', 'b']}
    model.rank = 3
    model.max_span_width = 5
    model.boundary_refinement = True
    model.start = nn.Linear(7, 6)
    model.end = nn.Linear(7, 6)
    model.span_bias = nn.Parameter(torch.randn(2))
    model.width_bias = nn.Parameter(torch.randn(5, 2))
    hidden = torch.randn(2, 9, 7, requires_grad=True)
    starts = model.start(hidden).reshape(2, 9, 2, 3)
    ends = model.end(hidden).reshape(2, 9, 2, 3)
    old = torch.stack([
        (starts * (F.pad(ends[:, w - 1:], (0, 0, 0, 0, 0, w - 1)) if w > 1 else ends)).sum(-1)
        / math.sqrt(3) + model.span_bias + model.width_bias[w - 1]
        for w in range(1, 6)], dim=2)
    new = model.span_logits(hidden)
    torch.testing.assert_close(old, new, rtol=0, atol=0)
    parameters = [hidden] + list(model.parameters())
    grad_old = torch.autograd.grad(old.square().sum(), parameters, retain_graph=True)
    grad_new = torch.autograd.grad(new.square().sum(), parameters)
    for left, right in zip(grad_old, grad_new):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-5)
    return dict(output_exact=True, gradient_close=True, rtol=1e-5, atol=1e-5,
                maximum_gradient_difference=max(float((a-b).abs().max()) for a,b in zip(grad_old,grad_new)))


def verify_loss_policy():
    model=nn.Module()
    model.schema={'labels':['fictional_label'],'fields':{}}
    model.max_span_width=1
    model.attribute_heads=nn.ModuleDict()
    model.case_head=nn.Linear(3,2)
    model.entity_representation=lambda hidden,spans:hidden.new_empty((0,256))
    hidden=torch.randn(1,2,3)
    logits=torch.full((1,2,1,1),-3.)
    window=dict(input_ids=[1,1],offsets=[(0,1),(1,2)],spans=[],attributes=[],pairs=[],
                ner_supervised=True,case_target=-100,case_weight=.25,document_windows=4,sample_weight=1.)
    legacy=training_loss(model,hidden,logits,[window])
    model.normalize_document_loss=True
    normalized=training_loss(model,hidden,logits,[window])
    torch.testing.assert_close(normalized*4,legacy)
    window.update(ner_supervised=False,case_target=1)
    plain_case=training_loss(model,hidden,logits,[window])
    model.case_class_weights=torch.tensor([1.,3.])
    weighted_case=training_loss(model,hidden,logits,[window])
    torch.testing.assert_close(weighted_case,plain_case*3)
    return dict(non_case_document_total_preserved=True,case_not_double_normalized=True,
                rare_case_weight_applied_once=True)


def length_audit(data_dir, tokenizer, schema):
    summary = {}
    patients, texts = {}, {}
    for split in ('train', 'validation', 'test'):
        rows = read(data_dir / (split + '.json'))
        real = [r for r in rows if not r.get('synthetic')]
        if split != 'train' and len(real) != len(rows):
            raise ValueError('Synthetic cases may only enter training')
        for row in real:
            for index, key in ((patients, row['patient_id']), (texts, row['text_sha256'])):
                if index.setdefault(key, split) != split:
                    raise ValueError('Frozen patient/text split overlap')
        lengths = []
        for row in real:
            count = len(tokenizer(row['text'], add_special_tokens=False, verbose=False)['input_ids'])
            lengths.append(dict(task_id=row['task_id'], tokens=count, characters=len(row['text'])))
        windows = {}
        for length in (384, 8192):
            _, audit = make_windows(rows, tokenizer, schema, length, 96, 48, True)
            windows[str(length)] = audit
        summary[split] = dict(real_cases=len(real), synthetic_cases=len(rows)-len(real),
                             min_tokens=min(r['tokens'] for r in lengths),
                             max_tokens=max(r['tokens'] for r in lengths),
                             over_384=sum(r['tokens']+2>384 for r in lengths),
                             over_8192=sum(r['tokens']+2>8192 for r in lengths),
                             rows=lengths, windows=windows)
    return dict(splits=summary, verified_no_patient_overlap=True,
                verified_no_exact_text_overlap=True, synthetic_training_only=True,
                length_unit='content tokens; window max_length includes two special tokens')


def preflight(args, out, cfg):
    target = out / 'preflight.json'
    if target.exists():
        result = read(target)
        if result['status'] != 'completed':
            raise ValueError('Previous preflight failed; preserve it and use a new run_id')
        return result
    result = dict(status='running', started_at=now(), span_equivalence=verify_span_equivalence(),loss_policy=verify_loss_policy())
    write_json(target, result)
    try:
        if not torch.cuda.is_available():
            raise ValueError('This paired 8K experiment requires the existing CUDA environment')
        tokenizer = AutoTokenizer.from_pretrained(cfg['base_model_path'], local_files_only=True)
        if read(Path(cfg['base_model_path'])/'config.json')['max_position_embeddings'] < 8192:
            raise ValueError('Local encoder does not support the requested 8192-token context')
        audit = length_audit(args.data_dir, tokenizer, cfg['schema'])
        write_json(out / 'length_audit.json', audit)
        rows = [r for r in read(args.data_dir/'train.json') if not r.get('synthetic')]
        row = max(rows, key=lambda r: len(r['text']))
        windows, _ = make_windows([row], tokenizer, cfg['schema'], 8192, 96, 48, True)
        window = max(windows, key=lambda w: len(w['input_ids']))
        device = torch.device('cuda')
        model = SchemaMultitaskModel(cfg['base_model_path'], cfg['schema'], 48, boundary_refinement=True).to(device)
        load_schema_checkpoint(model, args.initial_checkpoint/'best_weights.pt', device, cfg['base_model_path'])
        unfreeze_encoder_tail(model.encoder, 12)
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.negative_weight = 2.
        model.train()
        ids, mask, batch = collate([window] * args.batch_size, device)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = model.encode(ids, mask)
            logits = model.span_logits(hidden)
            objective = training_loss(model, hidden, logits, batch)
        if not torch.isfinite(objective):
            raise ValueError('Nonfinite full-context forward loss')
        objective.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise ValueError('Nonfinite or absent full-context backward gradients')
        torch.cuda.synchronize()
        result.update(status='completed', finished_at=now(), gpu=torch.cuda.get_device_name(),
                      full_context_tokens=ids.shape[1], training_task_id=row['task_id'],
                      forward_loss=float(objective.detach()), backward_gradients_finite=True,
                      gradient_tensors=len(gradients), seconds=time.perf_counter()-started,
                      peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                      gradient_checkpointing=True, attention_implementation=model.encoder.config._attn_implementation)
        result['batch_size'] = args.batch_size
        write_json(target, result)
        del model, hidden, logits, objective, gradients
        clear_gpu()
        print('PREFLIGHT', json.dumps(result), flush=True)
        return result
    except Exception as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        write_json(target, result)
        raise


def completed_stage(path):
    receipt_path = path/'experiment_receipt.json'
    if not receipt_path.exists():
        return False
    receipt = read(receipt_path)
    if receipt['status'] != 'completed_validation_only':
        raise ValueError(f'Incomplete existing stage {path}; use a new suite ID')
    for name, expected in receipt['outputs'].items():
        if sha256(path/name) != expected:
            raise ValueError(f'Changed completed stage output: {path/name}')
    return True


def evaluate_branch(checkpoint, fusion_path, selected_branch, rows, schema, device,
                    output_dir, length_override=None, direct_case_checkpoint=None):
    model, tokenizer, settings, cfg = load_extractor(checkpoint, device)
    if length_override:
        settings.max_length = length_override
    model.include_document_embedding = True
    predictions, timings = predict(model, prediction_inputs(rows), tokenizer, settings, device)
    conditional, _ = predict(model, rows, tokenizer, settings, device, gold_attributes=True)
    report = evaluate(rows, predictions, schema, conditional)
    report['detection'] = detection_audit(rows, predictions, schema)
    if fusion_path:
        fcfg = read(fusion_path/'model_config.json')
        head = EvidenceFusionModel(fcfg['text_size'], fcfg['evidence_size'],
                                   hidden_size=fcfg['hidden_size'], hierarchical_case=fcfg['hierarchical_case']).to(device)
        head.load_state_dict(torch.load(fusion_path/f'best_{selected_branch}.pt',map_location=device,weights_only=True),strict=True)
        head.eval()
        x,e,facts = feature_tensors(predictions,schema,device)
        with torch.inference_mode():
            outputs = head(x,e)[selected_branch]
        cases = serialize_predictions(rows,outputs,facts,schema['fields']['case_decision']['options'])
        report['fusion_case'] = metrics(outputs, supervision(rows,schema['fields']['case_decision']['options'],device),
                                        schema['fields']['case_decision']['options'])['case']
        byid = {r['task_id']:r for r in cases}
        for p in predictions:
            p['case_decision'] = byid[p['task_id']]['case_decision']
            p['case_probabilities'] = byid[p['task_id']]['case_probabilities']
        del head
    elif direct_case_checkpoint:
        case_model,case_tokenizer,case_settings,_=load_extractor(direct_case_checkpoint,device)
        case_model.case_only_prediction=True
        direct_cases,_=predict(case_model,prediction_inputs(rows),case_tokenizer,case_settings,device)
        options=schema['fields']['case_decision']['options']
        report['fusion_case']=case_metrics([options.index(r['case_decision']) for r in rows],
            [options.index(r['case_decision']) for r in direct_cases],options)
        report['selected_case_source']='independent_direct_case_validation_checkpoint'
        byid={r['task_id']:r for r in direct_cases}
        for prediction in predictions:
            case=byid[prediction['task_id']]
            prediction['case_decision']=case['case_decision']
            prediction['case_probabilities']=dict(zip(options,case['text_case_probabilities']))
        del case_model
    lengths = {r['task_id']:len(tokenizer(r['text'],add_special_tokens=False,verbose=False)['input_ids']) for r in rows}
    report['length_groups'] = {}
    for name, match in (('short_le_382',lambda n:n<=382),('long_gt_382',lambda n:n>382)):
        subset = [r for r in rows if match(lengths[r['task_id']])]
        tids = {r['task_id'] for r in subset}
        group = evaluate(subset,[p for p in predictions if p['task_id'] in tids],schema)
        report['length_groups'][name] = dict(cases=len(subset), entities=group['entities']['runs']['before']['overall']['micro'],
                                            case=group['case'])
    write_json(output_dir/'predictions.json',predictions)
    write_json(output_dir/'gold_entity_diagnostic.json',conditional)
    write_json(output_dir/'metrics.json',report)
    write_json(output_dir/'timings.json',timings)
    summary, ledger, case_rows = inspect(rows,predictions,schema)
    write_json(output_dir/'error_summary.json',summary)
    write_json(output_dir/'error_ledger.json',ledger)
    (output_dir/'review.html').write_text(render(summary,ledger,case_rows,'development_test'),encoding='utf-8')
    del model
    clear_gpu()
    return report, timings, predictions


def run_suite(args):
    torch.set_num_threads(4)
    cfg = read(args.initial_checkpoint/'model_config.json')
    out = args.output_root/'evaluation'/args.run_id
    if out.exists() and not args.resume:
        raise ValueError('Use a new suite run_id, or explicitly resume the same suite')
    out.mkdir(parents=True,exist_ok=args.resume)
    source_paths = [args.data_dir/(n+'.json') for n in ('train','validation','test','schema')]
    source_paths += [args.initial_checkpoint/'best_weights.pt',args.initial_checkpoint/'model_config.json']
    inputs = {str(p.resolve()):sha256(p) for p in source_paths}
    protocol_options={k:bool(getattr(args,k,False)) for k in ('normalize_document_loss','balanced_case','independent_case_checkpoint')}
    receipt_path = out/'suite_receipt.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        if receipt['inputs'] != inputs or receipt['epochs'] != args.epochs or receipt['batch_size'] != args.batch_size:
            raise ValueError('Resume inputs or training budget changed')
        if receipt.get('protocol_options',{k:False for k in protocol_options})!=protocol_options:
            raise ValueError('Resume supervision policy changed')
    else:
        receipt = dict(status='running',started_at=now(),inputs=inputs,epochs=args.epochs,batch_size=args.batch_size,
                       protocol_options=protocol_options,
                       code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                       working_tree_status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
                       code_files={str(p.relative_to(ROOT)):sha256(p) for p in
                                   [Path(__file__),ROOT/'modernbert_ml_backend/modeling/schema_multitask.py',
                                    ROOT/'modernbert_ml_backend/training/schema_experiment.py',
                                    ROOT/'modernbert_ml_backend/training/hybrid_experiment.py']},
                       protocol='Same initial checkpoint, frozen patient split, head architecture, random seed, epochs, last-12-layer policy, LR, sample weights, effective batch size 8, and gradient checkpointing. Change window length only; number of windows, optimizer steps and hard-negative pool naturally differ.',
                       test_scope='Previously used test is development diagnosis; no threshold or branch selection uses test. External new-real-batch acceptance remains required.',
                       relation_scope='Real labels positive-only; report known-positive recall, never complete relation precision/F1.',
                       training_feature_scope='Case heads use in-sample predicted train evidence, not patient-fold-out extraction; equal limitation in both paired arms.')
        write_json(receipt_path,receipt)
    try:
        preflight(args,out,cfg)
        if args.preflight_only:
            return
        if args.retry_long_run_id:
            if not args.resume or (out/'selection.json').exists():
                raise ValueError('Retry requires resume before selection was sealed')
            receipt.setdefault('long_arm_retries',[]).append(dict(run_id=args.retry_long_run_id,started_at=now(),
                prior_status=receipt['status'],code_files={str(p.relative_to(ROOT)):sha256(p) for p in
                [Path(__file__),ROOT/'modernbert_ml_backend/train_long_context.py']}))
            receipt['status']='running'
            write_json(receipt_path,receipt)
        schema = read(args.data_dir/'schema.json')
        components = {}
        for length in (384,8192):
            stage_prefix = args.retry_long_run_id if length == 8192 and args.retry_long_run_id else args.run_id
            run_id = f'{stage_prefix}_extractor_{length}'
            checkpoint = args.output_root/'training'/run_id
            if not completed_stage(checkpoint):
                settings = SimpleNamespace(stage='extractor',data_dir=args.data_dir,output_root=args.output_root,
                    run_id=run_id,base_model=Path(cfg['base_model_path']),epochs=args.epochs,seed=42,max_length=length,
                    stride=96,max_span_width=48,batch_size=args.batch_size,patience=3,threshold=.7,boundary_refinement=True,
                    validation_only=True,gradient_checkpointing=True,encoder_layers=12,encoder_lr=3e-6,head_lr=1e-4,
                    real_weight=5.,synthetic_weight=.1,negative_weight=2.,accumulation=8//args.batch_size,warmup_fraction=.1,
                    span_suppression_overlap=.8,selection_metric='ner',initial_checkpoint=args.initial_checkpoint,
                    validation_thresholds='0.5,0.7,0.8,0.9,0.95,0.98')
                for key,value in protocol_options.items():
                    setattr(settings,key,value)
                run(settings,args.data_dir)
                clear_gpu()
            fusion_path = args.output_root/'training'/f'{stage_prefix}_case_{length}'
            if not completed_stage(fusion_path):
                settings = SimpleNamespace(stage='fusion',data_dir=args.data_dir,extractor=checkpoint,
                    output_dir=fusion_path,epochs=120,seed=42,validation_only=True,hierarchical_case=True,
                    hidden_size=192,head_lr=.0005,real_weight=5.,synthetic_weight=.2,balanced_auxiliary=True,
                    feature_cache=None,entity_context_features=False,guide_cues=False)
                run_fusion(settings)
                clear_gpu()
            fr = read(fusion_path/'experiment_receipt.json')
            selected = max(fr['best_validation_case_macro_f1'],key=fr['best_validation_case_macro_f1'].get)
            components[str(length)] = dict(extractor=str(checkpoint.resolve()),case=str(fusion_path.resolve()),
                selected_case_branch=selected,validation_entity_f1=read(checkpoint/'experiment_receipt.json')['best_validation_score'],
                validation_case_f1=fr['best_validation_case_macro_f1'][selected],
                case_validation_branches=fr['best_validation_case_macro_f1'])
            item=components[str(length)]
            item['selected_case_source']='fusion'
            if args.independent_case_checkpoint:
                direct_path=checkpoint/'best_case'
                dc=read(direct_path/'model_config.json')
                item['direct_case_checkpoint']=str(direct_path.resolve())
                item['independent_direct_case_validation_f1']=dc['validation_macro_f1']
                if dc['validation_macro_f1']>item['validation_case_f1']:
                    item.update(selected_case_source='direct',selected_case_branch='direct',
                        validation_case_f1=dc['validation_macro_f1'])
        # Seal the decisions before reading any test reference for evaluation.
        selection = dict(selected_entity_length=max(components,key=lambda n:components[n]['validation_entity_f1']),
                         selected_case_length=max(components,key=lambda n:components[n]['validation_case_f1']),
                         components=components,policy='real validation only',created_at=now())
        selection_path = out/'selection.json'
        if selection_path.exists():
            previous = read(selection_path)
            if previous['components'] != components:
                raise ValueError('Existing sealed selection differs')
        else:
            write_json(selection_path,selection)
        receipt['selection_sha256_before_test_evaluation'] = sha256(selection_path)
        write_json(receipt_path,receipt)
        rows = read(args.data_dir/'test.json')
        device = torch.device('cuda')
        results = {}
        definitions = [('initial_384',args.initial_checkpoint,None,None,None,None),
                       ('initial_inference_8192',args.initial_checkpoint,None,None,8192,None)]
        for length, item in components.items():
            direct=Path(item['direct_case_checkpoint']) if item['selected_case_source']=='direct' else None
            definitions.append((f'retrained_{length}',Path(item['extractor']),None if direct else Path(item['case']),item['selected_case_branch'],None,direct))
        for name, checkpoint, fusion_path, branch, override, direct_case_path in definitions:
            destination = out/name
            if destination.exists():
                raise ValueError('Preserve prior evaluation; use a new suite ID for reevaluation')
            destination.mkdir()
            print('EVALUATING',name,flush=True)
            report,timings,predictions = evaluate_branch(checkpoint,fusion_path,branch,rows,schema,device,destination,override,direct_case_path)
            times = [r['milliseconds'] for r in timings]
            results[name] = dict(entities=report['entities']['runs']['before']['overall']['micro'],
                                direct_case=report['case'],selected_case=report.get('fusion_case'),
                                attributes=report['attributes'],detection=report['detection'],relations=report['relations'],
                                length_groups=report['length_groups'],total_inference_ms=sum(times),
                                p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),
                                windows=sum(r['windows'] for r in timings))
            write_json(out/'comparison.json',results)
        # Reconstruct long encoder and case weights once more for exact replay.
        item = components['8192']
        repeat = out/'reloaded_8192'
        repeat.mkdir()
        direct=Path(item['direct_case_checkpoint']) if item['selected_case_source']=='direct' else None
        _,_,second = evaluate_branch(Path(item['extractor']),None if direct else Path(item['case']),item['selected_case_branch'],
                                      rows,schema,device,repeat,direct_case_checkpoint=direct)
        first = read(out/'retrained_8192/predictions.json')
        if first != second:
            raise ValueError('Long-context checkpoint replay changed predictions')
        write_json(out/'reload_receipt.json',dict(status='completed',all_predictions_exact=True,
                   cases=len(rows),input_contract='task_id and text only; gold conditioning restricted to separately named attribute diagnostics',
                   predictions_sha256=sha256(out/'retrained_8192/predictions.json')))
        receipt.update(status='completed',finished_at=now(),components=components,comparison=results,
                       inputs_unchanged=all(sha256(Path(p))==h for p,h in inputs.items()),
                       outputs={str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file() and p!=receipt_path})
        write_json(receipt_path,receipt)
        print('LONG_CONTEXT_COMPLETED',out,flush=True)
    except Exception as exc:
        receipt.update(status='failed',error_type=type(exc).__name__,error=str(exc),finished_at=now())
        write_json(receipt_path,receipt)
        raise
