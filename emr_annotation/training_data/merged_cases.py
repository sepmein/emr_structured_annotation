"""Join the October freeze and screening ledger to the December training split."""
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import subprocess
import zipfile

from emr_annotation.training_data.schema_multitask import sha256, write_json
from emr_annotation.training_data.screened_cases import weak_label


def normalized(text):
    return re.sub(r'\s+', '', text)


def match_row(text, records):
    exact = [r for r in records if r['text']==text]
    if len(exact)==1:
        return exact[0]
    close = [r for r in records if abs(len(text)-len(r['text'])) <= max(50,.03*len(text))
             and SequenceMatcher(None,text,r['text']).ratio()>=.99]
    return close[0] if len(close)==1 else None


def prepare_merged(root, run_id):
    prior = root/'training_data/screened_001'
    out = root/'training_data'/run_id
    october = root.parent/'emr_data_1_20261008'
    trial = root.parent/'schema_training_trial_20261011_v001'
    human = trial/'training_data/run_hybrid_002'
    old_receipt = trial/'training/run_normalized_context_001_extractor_8192/experiment_receipt.json'
    read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
    inputs = {}
    for directory, hashes in [(prior,read(prior/'audit.json')['outputs']),
                              (human,read(old_receipt)['inputs'])]:
        for name,digest in hashes.items():
            path = directory/name
            if sha256(path)!=digest:
                raise ValueError('Frozen source changed')
            inputs[str(path)] = digest
    if read(prior/'schema.json')!=read(human/'schema.json'):
        raise ValueError('Schema mismatch')
    source = Path('data/second_batch_20261201/label_studio_tasks_202632.json')
    manifest = root/'data_preparation/run_20261201_pneumonia_001/manifest.json'
    if sha256(source)!=read(manifest)['input']['sha256']:
        raise ValueError('Second batch changed')
    paths = [source,manifest,Path(__file__),october/'_parsed_records.json',
             october/'label_studio_all_valid_327.json',october/'screening_audit.json']
    inputs.update({str(p):sha256(p) for p in paths})
    raw = {r['row']:str(r['data']['patient_id']) for r in read(october/'_parsed_records.json')}
    records = [r['data'] for r in read(october/'label_studio_all_valid_327.json')]
    decisions = {r['源Excel行号']:r['筛选结论'] for r in read(october/'screening_audit.json')}
    if len(raw)!=327 or any(decisions[r['source_row']]!=r['screening_status'] for r in records):
        raise ValueError('October ledger mismatch')
    splits = {k:read(prior/(k+'.json')) for k in ('train','validation','test')}
    for name in ('retained_2200.json','excluded_745.zip'):
        path = manifest.parent/name
        inputs[str(path)] = sha256(path)
        if inputs[str(path)]!=read(manifest)['outputs'][name]['sha256']:
            raise ValueError('Screening export changed')
    retained = read(manifest.parent/'retained_2200.json')
    with zipfile.ZipFile(manifest.parent/'excluded_745.zip') as archive:
        excluded = json.loads(archive.read('excluded_745.json'))
    def patient_of(row):
        if 'source_task_id' in row:
            return str(retained[int(row['source_task_id'][1:])-1]['patient_id'])
        return str(excluded[int(row['task_id'].split('_')[-1])-1]['patient_id'])
    patients = {patient_of(r) for rows in splits.values() for r in rows}
    held_patients = {patient_of(r) for k in ('validation','test') for r in splits[k]}
    existing = {normalized(r['text']) for rows in splits.values() for r in rows}
    held = {normalized(r['text']) for k in ('validation','test') for r in splits[k]}
    groups, seen, mapped, skipped = {}, set(), set(), []
    adjudicated = {}
    for k in ('validation','test','train'):
        selected = []
        for row in read(human/(k+'.json')):
            if row['synthetic']:
                continue
            match = match_row(row['text'],records)
            if not match:
                if k!='train':
                    raise ValueError('Unmapped human holdout')
                skipped.append(row['task_id'])
                continue
            i = match['source_row']
            mapped.add(i)
            patient = raw[i]
            text = normalized(row['text'])
            if groups.setdefault(patient,k)!=k or text in seen:
                raise ValueError('October patient or text split conflict')
            seen.add(text)
            if k!='train' and (patient in patients or text in existing):
                raise ValueError('October holdout overlaps December')
            if k=='train' and (patient in held_patients or text in held):
                skipped.append(row['task_id'])
                continue
            keep = ('task_id','text','patient_id','entities','relations','ner_supervised',
                    'relations_supervised','relations_complete','case_decision','reference_status')
            selected.append({field:row[field] for field in keep})
        adjudicated[k] = selected
    forbidden = {raw[r['source_row']] for r in records if r['screening_status']!='明确无关剔除'}
    forbidden.update(groups)
    weak = []
    for r in records:
        i = r['source_row']
        patient = raw[i]
        text = normalized(r['text'])
        if (not patient or patient in forbidden or patient in patients or i in mapped or
                not text or text in existing or text in seen or r['screening_status']!='明确无关剔除'):
            continue
        if weak_label(r,'no_signal')!='非目标':
            continue
        key = f'october_excluded_{i}'
        weak.append(dict(task_id=key,patient_id=key,text=r['text'],case_decision='非目标',
                         entities=[],relations=[],ner_supervised=False,relations_supervised=False,
                         sample_weight=.35,reference_status='screening_weak_case'))
        forbidden.add(patient)
        seen.add(text)
    priority = {normalized(r['text']) for r in adjudicated['train']}
    replaced = [r['task_id'] for r in splits['train'] if normalized(r['text']) in priority]
    train = [r for r in splits['train'] if r['task_id'] not in replaced]+adjudicated['train']+weak
    if len({normalized(x['text']) for x in train})!=len(train):
        raise ValueError('Duplicate training text')
    out.mkdir(parents=True,exist_ok=False)
    for name in ('test.json','validation.json','label_config.xml','schema.json'):
        (out/name).write_bytes((prior/name).read_bytes())
    write_json(out/'train.json',train)
    for k in ('validation','test'):
        write_json(out/('human_'+k+'.json'),adjudicated[k])
    audit = dict(stage='training_data',run_id=run_id,inputs=inputs,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        dirty=subprocess.check_output(['git','status','--short'],text=True),
        count=len(train),human={k:len(v) for k,v in adjudicated.items()},skipped=skipped,
        october_weak=len(weak),weak_weight=.35,counts=Counter(x['case_decision'] for x in train),
        replaced=replaced,policy='October matched adjudications take priority in training. Exclude cross-split patients. One unrelated weak case per remaining eligible patient. Historical splits retained.',
        outputs={p.name:sha256(p) for p in out.iterdir()})
    write_json(out/'audit.json',audit)
    print(audit['count'],audit['human'],audit['counts'],len(skipped),len(weak))
