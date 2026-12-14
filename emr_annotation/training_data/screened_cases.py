"""Select low-weight case-only examples from the December screening ledger."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

from emr_annotation.data_preparation.pneumonia_screening import clinical_hits, screen, RESP
from emr_annotation.training_data.schema_multitask import sha256, write_json

# Cap correlated screening reasons, prioritizing missing narratives and explicit alternatives.
LIMITS = {'insufficient': 22, 'other_explanation': 40, 'history_or_negated': 34,
          'no_signal': 40, 'upper_only': 2, 'fever_only': 40, 'resp_fever': 96}


def weak_label(record, reason):
    hits, narrative, _ = clinical_hits(record)
    active = {h.key for h in hits if h.polarity == 'current'}
    text = record['text']
    if reason == 'insufficient' and not narrative:
        return '信息不足'
    if not narrative or re.search('病史同前|前症复诊|检查如前|正文截断', text):
        return None
    if reason == 'resp_fever':
        if any(h.recent and h.key == 'fever' and h.polarity == 'current' for h in hits):
            return '待专业复核'
        return None
    if reason not in LIMITS or reason == 'insufficient':
        return None
    if active & (RESP | {'image','effusion','lower','direct','pathogen','pathogen_unclear'}):
        return None
    if re.search('待排|不除外|肺部异常|肺部感染|肺部阴影|磨玻璃|支气管扩张|肺实变', text):
        return None
    return '非目标'


def prepare(root, run_id):
    prior = root/'training_data/gpt_002'
    source = root/'data_preparation/run_20261201_pneumonia_001'
    out = root/'training_data'/run_id
    read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
    manifest = read(source/'manifest.json')
    for name, info in manifest['outputs'].items():
        if sha256(source/name) != info['sha256']:
            raise ValueError('Screening file hash mismatch')
    for name, digest in read(root/'training/gpt_002/experiment_receipt.json')['inputs'].items():
        if sha256(prior/name) != digest:
            raise ValueError('Prior training input changed')
    retained = read(source/'retained_2200.json')
    with zipfile.ZipFile(source/'excluded_745.zip') as z:
        excluded = json.loads(z.read('excluded_745.json'))
    with (source/'screening_decisions.csv').open(encoding='utf-8-sig') as f:
        ledger = [r for r in csv.DictReader(f) if r['去留']=='剔除']
    if len(excluded)!=745 or sorted(int(r['结果文件内序号']) for r in ledger)!=list(range(1,746)):
        raise ValueError('Incomplete screening ledger')
    patients = {str(r['patient_id']) for r in retained}
    texts = {re.sub(r'\s+', '', r['text']) for r in retained}
    splits = {k:read(prior/(k+'.json')) for k in ('train','validation','test')}
    for rows in splits.values():
        texts.update(re.sub(r'\s+', '', r['text']) for r in rows)
    candidates = defaultdict(list)
    for row in ledger:
        reason = row['主要理由代码']
        if reason not in LIMITS:
            continue
        i = int(row['结果文件内序号'])
        r = excluded[i-1]
        if screen(r).reason != reason:
            raise ValueError('Screening reason mismatch')
        label = weak_label(r, reason)
        if label and r.get('patient_id') and r['text'].strip():
            candidates[reason].append((i,label))
    added, lineage = [], []
    for reason, limit in LIMITS.items():
        count = 0
        for i,label in sorted(candidates[reason],key=lambda pair:hashlib.sha256(f'42:{pair[0]}'.encode()).digest()):
            r = excluded[i-1]
            patient, text = str(r['patient_id']), re.sub(r'\s+', '', r['text'])
            if patient in patients or text in texts:
                continue
            patients.add(patient)
            texts.add(text)
            key = f'excluded_{i:04}'
            lineage.append(dict(task_id=key,position=i,reason=reason,label=label))
            added.append(dict(task_id=key,patient_id=key,text=r['text'],case_decision=label,
                              entities=[],relations=[],ner_supervised=False,relations_supervised=False,
                              reference_status='screening_weak_case',sample_weight=.35))
            count += 1
            if count == limit:
                break
    if not added:
        raise ValueError('No eligible cases')
    out.mkdir(parents=True,exist_ok=False)
    for name in ('test.json','validation.json','schema.json','label_config.xml'):
        (out/name).write_bytes((prior/name).read_bytes())
    write_json(out/'train.json',splits['train']+added)
    write_json(out/'lineage.json',lineage)
    audit = dict(stage='training_data',run_id=run_id,prior=str(prior),screening=str(source),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        dirty=subprocess.check_output(['git','status','--short'],text=True),
        inputs={str(p):sha256(p) for p in [source/'manifest.json',prior/'train.json',Path(__file__),
                Path('documentation/annotation/annotation_guide_v2.1.1.md')]},
        limits=LIMITS, seed=42, weak_weight=.35, weak_cases=len(added),
        selection='Unique patients outside retained 2200, normalized texts disjoint. Weak training only, no clinical adjudication.',
        counts=Counter(r['case_decision'] for r in added), reasons=Counter(r['reason'] for r in lineage),
        outputs={p.name:sha256(p) for p in out.iterdir()})
    write_json(out/'audit.json',audit)
    print(audit['counts'],audit['reasons'],flush=True)
