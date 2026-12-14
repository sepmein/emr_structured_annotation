from emr_annotation.training_data.merged_cases import *
from collections import defaultdict
root=Path('output/second_batch_20261201').resolve()
old=root/'training_data/merged_001'
new=root/'training_data/reviewed_2200_001'
prep=root/'data_preparation/run_20261201_pneumonia_001'
october=root.parent/'emr_data_1_20261008'
inputs={}
def read(p):
 inputs[str(p)]=sha256(p)
 return json.loads(p.read_text(encoding='utf-8-sig'))
for d in [old,new]:
 for name,h in read(root/'training'/d.name/'experiment_receipt.json')['inputs'].items():
  assert sha256(d/name)==h
assert read(old/'schema.json')==read(new/'schema.json')
ret=read(prep/'retained_2200.json')
z=prep/'excluded_745.zip'
inputs[str(z)]=sha256(z)
with zipfile.ZipFile(z) as f: ex=json.loads(f.read('excluded_745.json'))
raw={r['row']:str(r['data']['patient_id']) for r in read(october/'_parsed_records.json')}
records=[r['data'] for r in read(october/'label_studio_all_valid_327.json')]
def patient(r):
 k=r['task_id']
 if k.startswith('pgpt'): return str(ret[int(r['source_task_id'][1:])-1]['patient_id'])
 if k.startswith('excl'): return str(ex[int(k.split('_')[-1])-1]['patient_id'])
 if k.startswith('october'): return raw[int(k.split('_')[-1])]
 return raw[match_row(r['text'],records)['source_row']]
splits=['train','validation','test']
extra={'train':[r for r in read(old/'train.json') if r['reference_status']!='gpt_pseudo_label']}
for k in splits[1:]:extra[k]=read(old/('human_'+k+'.json'))
gpt={k:read(new/(k+'.json')) for k in splits}
ids={k:{patient(r) for r in rows} for k,rows in gpt.items()}
texts={k:{normalized(r['text']) for r in rows} for k,rows in gpt.items()}
for k,rows in extra.items():
 print(k,Counter((r['task_id'][:3],j,normalized(r['text']) in texts[j]) for r in rows for j in splits if patient(r) in ids[j] or normalized(r['text']) in texts[j]))
priority={normalized(r['text']) for r in extra['train']}
duplicates=[r['task_id'] for rows in gpt.values() for r in rows if normalized(r['text']) in priority]
assert len(duplicates)==3
train_patients={patient(r) for r in extra['train']}
duplicates.extend(r['task_id'] for k in splits[1:] for r in gpt[k] if patient(r) in train_patients and r['task_id'] not in duplicates)
print('removed',len(duplicates))
out=root/'training_data/full_fusion_002'
out.mkdir(exist_ok=False)
seen=set()
groups={}
for k in splits:
 rows=[r for r in gpt[k] if r['task_id'] not in duplicates]
 for r in rows+extra[k]:
  t=normalized(r['text'])
  assert t and t not in seen and groups.setdefault(patient(r),k)==k
  seen.add(t)
 if k=='train': rows+=extra[k]
 else: write_json(out/('human_'+k+'.json'),extra[k])
 write_json(out/(k+'.json'),rows)
 print(k,len(rows),Counter(r['case_decision'] for r in rows))
for name in ['schema.json','label_config.xml']:
 (out/name).write_bytes((new/name).read_bytes())
 inputs[str(new/name)]=sha256(new/name)
inputs[__file__]=sha256(Path(__file__))
write_json(out/'audit.json',dict(stage='training_data',run_id=out.name,inputs=inputs,removed_gpt=duplicates,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dirty=subprocess.check_output(['git','status','--short'],text=True),policy='Reviewed split plus merged human and screening rows. Human priority. Disjoint patient and normalized text. Weak classification only weight 0.35.',outputs={p.name:sha256(p) for p in out.iterdir()}))

