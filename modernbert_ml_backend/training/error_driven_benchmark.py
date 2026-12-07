"""Resident, text-only benchmark of the selected error-driven pipeline.

Loads verified immutable artifacts once. Reuses the production prediction,
feature, head serialization, candidate and binding functions. Equivalence to
the fresh reconstruction path is checked before timing; no answers are replayed.
"""
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time

import joblib
import numpy as np
import torch

from emr_annotation.annotation_analysis.annotation_timing import quantile, LENGTH_BINS
from emr_annotation.evaluation.explicit_evidence_binding import bind
from emr_annotation.training_data.schema_multitask import sha256, write_json
from modeling.evidence_fusion import EvidenceFusionModel
from training.hybrid_experiment import read, load_extractor, prediction_inputs, feature_tensors, serialize_predictions
from training.schema_experiment import predict
from training.small_case_experiment import observable_features, load_bundle, probabilities, serial
from training.error_driven_experiment import apply_candidates
from training.error_driven_inference import predict_selected

ROOT = Path(__file__).resolve().parents[2]


def gpu_processes():
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True)
    competing = [line for line in apps.splitlines() if 'python.exe' in line.lower()
                 and int(line.split(',', 1)[0].strip()) != os.getpid()]
    if competing:
        raise RuntimeError('Another Python process is using GPU; run after its work completes')
    return apps.splitlines()


class ResidentPipeline:
    """Benchmark adapter; checkpoint I/O and integrity checks precede timing."""

    def __init__(self, config, device):
        self.config, self.device, self.artifacts = config, device, {}

        def check(path, expected):
            path = Path(path)
            actual = sha256(path)
            if actual != expected:
                raise ValueError('Changed pipeline artifact: ' + str(path))
            self.artifacts[str(path.resolve())] = actual
        check(config['baseline_case_config'], config['baseline_case_config_sha256'])
        cfg = self.cfg = read(config['baseline_case_config'])
        if cfg['ner_extractor_sha256'] != config['base_extractor_sha256']:
            raise ValueError('Different NER extractor')
        check(Path(cfg['small_path'])/'model_config.json', cfg['small_config_sha256'])
        check(Path(cfg['neural_path'])/'model_config.json', cfg['neural_config_sha256'])
        nc = self.nc = read(Path(cfg['neural_path'])/'model_config.json')
        sc = self.sc = read(Path(cfg['small_path'])/'model_config.json')
        expected = {cfg['ner_extractor_path']: cfg['ner_extractor_sha256'],
                    nc['extractor_path']: nc['extractor_sha256'], sc['extractor_path']: sc['extractor_sha256']}
        if sc.get('text_extractor_path'):
            expected[sc['text_extractor_path']] = sc['text_extractor_sha256']
        self.extractors = {}
        for path, digest in expected.items():
            check(Path(path)/'best_weights.pt', digest)
            model, tokenizer, settings, model_config = load_extractor(path, device)
            model.include_entity_embeddings = nc.get('entity_context_features', False) and path == nc['extractor_path']
            self.extractors[path] = model, tokenizer, settings, model_config
        branch = self.branch = cfg['auxiliary_neural_branch']
        head_path = Path(cfg['neural_path'])/('best_'+branch+'.pt')
        check(head_path, nc['checkpoint_sha256'][branch])
        state = torch.load(head_path, map_location=device, weights_only=True)
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Nonfinite neural weights')
        self.network = EvidenceFusionModel(nc['text_size'], nc['evidence_size'],
            hidden_size=nc.get('hidden_size', 128), hierarchical_case=nc.get('hierarchical_case', False)).to(device)
        self.network.load_state_dict(state, strict=True)
        self.network.eval()
        self.small = None
        if cfg['selected_case']['family'] == 'small':
            self.small, _, _ = load_bundle(Path(cfg['small_path']), cfg['selected_case']['branch'])
        self.candidate = None
        if config.get('candidate_heads'):
            check(config['candidate_heads'], config['candidate_heads_sha256'])
            self.candidate = joblib.load(config['candidate_heads'])

    @torch.inference_mode()
    def predict(self, tasks):
        tasks = prediction_inputs(tasks)
        cfg, nc, sc = self.cfg, self.nc, self.sc
        cache, timings = {}, {}
        for path, (model, tokenizer, settings, _) in self.extractors.items():
            cache[path], timings[path] = predict(model, tasks, tokenizer, settings, self.device)
        x, e, facts = feature_tensors(cache[nc['extractor_path']], cfg['schema'], self.device,
            nc.get('entity_context_features', False), nc.get('guide_cues', False))
        logits = self.network(x, e)[self.branch]
        options = cfg['schema']['fields']['case_decision']['options']
        # The selected reconstruction also creates these observable features.
        features = observable_features(cache[sc['extractor_path']], cfg['schema'])
        if sc.get('text_extractor_path'):
            features['embedding'] = observable_features(cache[sc['text_extractor_path']], cfg['schema'])['embedding']
        features['semantic_fusion'] = np.concatenate([features['embedding'], features['evidence']], axis=1)
        result = serialize_predictions(tasks, logits, facts, options)
        if self.small is not None:
            selected = serial(tasks, probabilities(self.small, features, options), options)
            for row, choice in zip(result, selected):
                row.update(case_decision=choice['case_decision'], case_probabilities=choice['case_probabilities'])
        for row, extraction in zip(result, cache[cfg['ner_extractor_path']]):
            row.update(text=extraction['text'], entities=extraction['entities'], relations=extraction['relations'],
                       case_model=cfg['selected_case']['family']+'_'+cfg['selected_case']['branch'])
        if self.candidate:
            result = apply_candidates(result, self.candidate['entity_heads'], self.candidate['entity_choices'])
        return bind(result, self.config['schema'], self.config['fields'], self.config['anatomical_guard']), timings


def identity(row):
    """Ignore floating scores; require exact spans, labels, attributes and relations."""
    entities = sorted((e['start'], e['end'], e['label'], tuple(sorted(e.get('attributes', {}).items()))) for e in row['entities'])
    index = {e['id']: (e['start'], e['end'], e['label']) for e in row['entities']}
    relations = sorted((index[r['from_id']], index[r['to_id']], r['type']) for r in row['relations'])
    return row['task_id'], row['case_decision'], entities, relations


def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sync = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
    config_path = args.model_dir/'model_config.json'
    config, tasks, verification_tasks = read(config_path), read(args.input), read(args.verify_input)
    if args.repetitions < 1 or not tasks:
        raise ValueError('Need nonempty inputs and positive repetitions')
    if len({r['task_id'] for r in tasks}) != len(tasks):
        raise ValueError('Duplicate benchmark task IDs')
    receipt = dict(status='running', stage='evaluation', created_at=datetime.now(timezone.utc).isoformat(),
        device=str(device), gpu=torch.cuda.get_device_name() if device.type == 'cuda' else None,
        python=platform.python_version(), torch=torch.__version__, num_threads=4,
        precision='encoder CUDA bfloat16 autocast; heads retain saved precision', repetitions=args.repetitions,
        input_contract='task_id_and_exact_text_only', batch_size=1,
        measurement='Resident full-text pipeline: tokenization, every encoder window, decode, features, selected case head, candidates, binding; synchronized wall time. Excludes weight load, artifact hashes, I/O, HTTP, queueing. Not a sustained concurrency capacity test.',
        code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        working_tree=subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True),
        inputs={str(p.resolve()): sha256(p) for p in (config_path, args.input, args.verify_input)},
        code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in (Path(__file__), ROOT/'modernbert_ml_backend/training/error_driven_inference.py', ROOT/'modernbert_ml_backend/training/modular_evaluation.py', ROOT/'modernbert_ml_backend/training/schema_experiment.py', ROOT/'modernbert_ml_backend/modeling/schema_multitask.py', ROOT/'emr_annotation/evaluation/explicit_evidence_binding.py')})
    write_json(out/'benchmark_receipt.json', receipt)
    try:
        # Windows WDDM also reports desktop graphics apps; only another Python
        # compute process blocks this particular isolated model measurement.
        receipt['gpu_processes_before'] = gpu_processes()
        write_json(out/'benchmark_receipt.json', receipt)
        print('VERIFY_FRESH_RECONSTRUCTION', len(verification_tasks), flush=True)
        fresh, _ = predict_selected(config, verification_tasks)
        sync()
        start = time.perf_counter()
        runtime = ResidentPipeline(config, device)
        sync()
        receipt['resident_load_seconds'] = time.perf_counter()-start
        resident, _ = runtime.predict(verification_tasks)
        if [identity(r) for r in fresh] != [identity(r) for r in resident]:
            raise ValueError('Resident prediction differs from fresh reconstruction')
        max_difference = max(abs(a['case_probabilities'][k]-b['case_probabilities'][k])
            for a, b in zip(fresh, resident) for k in a['case_probabilities'])
        if max_difference > 1e-6:
            raise ValueError('Changed case probabilities')
        receipt['equivalence'] = dict(cases=len(fresh), exact_entities_attributes_relations_cases=True,
            max_case_probability_difference=max_difference, against='actual fresh reconstruction; no cached answers')
        del fresh, resident
        # Prime both short and longest full-text paths before any recorded row.
        start = time.perf_counter()
        for row in (min(tasks, key=lambda r: len(r['text'])), max(tasks, key=lambda r: len(r['text']))):
            runtime.predict([row])
        sync()
        receipt['warmup_seconds'] = time.perf_counter()-start
        receipt['artifacts'] = runtime.artifacts
        print('VERIFIED_AND_WARMED', receipt['resident_load_seconds'], receipt['warmup_seconds'], flush=True)
        metadata, samples = {}, {r['task_id']: [] for r in tasks}
        for row in tasks:
            lengths = {path: len(tokenizer(row['text'], add_special_tokens=False, truncation=False)['input_ids'])
                       for path, (_, tokenizer, _, _) in runtime.extractors.items()}
            metadata[row['task_id']] = dict(task_id=row['task_id'], characters=len(row['text']),
                text_sha256=hashlib.sha256(row['text'].encode()).hexdigest(), tokens_by_extractor=lengths)
        total_seconds = 0.
        for repetition in range(args.repetitions):
            gpu_processes()
            ordered = tasks.copy()
            random.Random(20261012+repetition).shuffle(ordered)
            for i, row in enumerate(ordered, 1):
                sync(); start = time.perf_counter()
                prediction, timing = runtime.predict([row])
                sync(); elapsed = time.perf_counter()-start
                total_seconds += elapsed
                samples[row['task_id']].append(elapsed*1000)
                metadata[row['task_id']]['windows_by_extractor'] = {path: values[0]['windows'] for path, values in timing.items()}
                if repetition == 0:
                    metadata[row['task_id']]['predicted_entities'] = len(prediction[0]['entities'])
                if i % 15 == 0 or i == len(ordered):
                    print('MEASURED', repetition+1, i, len(ordered), round(elapsed*1000, 2), flush=True)
            write_json(out/('repetition_'+str(repetition+1)+'.json'), samples)
        rows = [{**metadata[r['task_id']], 'milliseconds': statistics.median(samples[r['task_id']]),
                 'repetitions_ms': samples[r['task_id']]} for r in tasks]
        groups = []
        for low, high, name in LENGTH_BINS:
            values = [r['milliseconds'] for r in rows if low <= r['characters'] < high]
            groups.append(dict(label=name, cases=len(values), median_ms=quantile(values, .5), p95_ms=quantile(values, .95)))
        values = [r['milliseconds'] for r in rows]
        all_samples = [v for r in rows for v in r['repetitions_ms']]
        for path, digest in runtime.artifacts.items():
            if sha256(path) != digest:
                raise ValueError('Artifact changed during timing: '+path)
        receipt['code_unchanged_during_measurement'] = all(sha256(ROOT/path) == digest
            for path, digest in receipt['code_sha256'].items())
        if not receipt['code_unchanged_during_measurement']:
            raise ValueError('Prediction code changed during timing')
        receipt['gpu_processes_after'] = gpu_processes()
        summary = dict(cases=len(rows), p50_ms=quantile(values, .5), p95_ms=quantile(values, .95),
            p99_ms=quantile(values, .99), min_ms=min(values), max_ms=max(values),
            sample_p50_ms=quantile(all_samples, .5), sample_p95_ms=quantile(all_samples, .95),
            serial_cases_per_second=len(all_samples)/total_seconds, timed_pipeline_seconds=total_seconds)
        write_json(out/'model_speed.json', dict(summary=summary, rows=rows, length_groups=groups,
            measurement=receipt['measurement'], device=receipt['gpu'] or str(device), repetitions=args.repetitions))
        receipt.update(status='completed', finished_at=datetime.now(timezone.utc).isoformat(),
            summary=summary, artifacts_unchanged=True, outputs={p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.name!='benchmark_receipt.json'})
        write_json(out/'benchmark_receipt.json', receipt)
        print('BENCHMARK_COMPLETED', summary, flush=True)
    except Exception as error:
        receipt.update(status='failed', error_type=type(error).__name__, error=str(error))
        write_json(out/'benchmark_receipt.json', receipt)
        raise
