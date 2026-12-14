from training.screened_adapter import *
from training.schema_experiment import evaluate
from emr_annotation.training_data.merged_cases import normalized,match_row
import zipfile,json
out=Path(__file__).parent
torch.set_num_threads(4)
device=torch.device('cuda')
old='merged_001'
new='reviewed_2200_001'
tr=BATCH/'training'
data=BATCH/'training_data'
inputs={}
def get(p):
 inputs[str(p)]=sha256(p)
 return read(p)
def rows(n,k):return get(data/n/(k+'.json'))
prep=BATCH/'data_preparation/run_20261201_pneumonia_001'
ret=get(prep/'retained_2200.json')
z=prep/'excluded_745.zip'
inputs[str(z)]=sha256(z)
with zipfile.ZipFile(z) as f: ex=json.loads(f.read('excluded_745.json'))
def patient(r):
 return str((ret[int(r['source_task_id'][1:])-1] if 'source_task_id' in r else ex[int(r['task_id'].split('_')[-1])-1])['patient_id'])
october=BATCH.parent/'emr_data_1_20261008'
octids={r['row']:str(r['data']['patient_id']) for r in get(october/'_parsed_records.json')}
records=[r['data'] for r in get(october/'label_studio_all_valid_327.json')]
blocked={patient(r) for k in ['train','validation'] for r in rows('screened_001',k)}|set(octids.values())
used=rows(new,'train')+rows(new,'validation')
used_ids={patient(r) for r in used}
texts={normalized(r['text']) for n in [old,new] for k in ['train','validation'] for r in rows(n,k)}
g=[r for r in rows(new,'test') if patient(r) not in blocked|used_ids and normalized(r['text']) not in texts]
h=[r for r in rows(old,'human_test') if octids[match_row(r['text'],records)['source_row']] not in used_ids and normalized(r['text']) not in texts]
sets={'human':h,'gpt':g}
report=dict(stage='evaluation',inputs=inputs,script=sha256(__file__),git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dirty=bool(subprocess.check_output(['git','status','--porcelain'])),counts={k:len(v) for k,v in sets.items()},results={})
print(report['counts'])
assert len(g)==184 and len(h)==27
assert {r['task_id'] for r in g} <= {r['task_id'] for r in rows('full_fusion_002','test')}
assert h==rows('full_fusion_002','human_test')
for n in ['full_fusion_002']:
 path=tr/n
 rec=get(path/'experiment_receipt.json')
 inputs[str(path)]=sha256(path/'best_weights.pt')
 assert inputs[str(path)]==rec['outputs']['best_weights.pt']
 model,tok,args,cfg=load_extractor(path,device)
 model.include_document_embedding=False
 for k,v in sets.items():
  pred,_=predict(model,prediction_inputs(v),tok,args,device)
  m=evaluate(v,pred,cfg['schema'])
  a=m['attributes'].values()
  report['results'][n+k]=dict(entity=m['entities']['runs']['before']['overall']['micro']['f1'],attribute=sum(x['correct'] for x in a)/sum(x['support'] for x in a),case=m['case'],relation=m['relations'])
  print(n,k,report['results'][n+k]['entity'])
 del model
extractor=load_extractor(BASE,device)
inputs[str(BASE)]=sha256(BASE/'best_weights.pt')
adapter=tr/'full_adapter_002'
receipt=get(adapter/'receipt.json')
for k,v in sets.items():
 batch=pack(features(v,extractor,device),device)
 for mode in ['fusion']:
  p=adapter/(mode+'.pt')
  inputs[str(p)]=sha256(p)
  assert inputs[str(p)]==receipt['weights'][mode]
  report['results'][mode+k]=dict(case=score(targets(v,device),infer(batch,restore(p,device))))
write_json(out/'report.json',report)

