"""Convert the second batch T-number export using only the named teacher."""
from pathlib import Path
import json
import re
from emr_annotation.annotation.schema import load_double_annotation_schema
from emr_annotation.training_data.schema_multitask import prepare_views, sha256


def prepare_predictions(source, retained, schema_path, out, teacher, seed=42):
    sources = [dict(path=str(p), sha256=sha256(p)) for p in (source, retained)]
    original = json.loads(Path(retained).read_text(encoding='utf-8-sig'))
    patients, tasks, seen = {}, [], set()
    for row in json.loads(Path(source).read_text(encoding='utf-8-sig')):
        key, text = row['data']['task_id'], row['data']['text']
        if not re.fullmatch(r'T[0-9]{4}', key) or key in seen or not 1 <= int(key[1:]) <= len(original):
            raise ValueError('Invalid or duplicate task')
        seen.add(key)
        raw = original[int(key[1:])-1]
        patient = raw['patient_id']
        if not patient or sum(text[i:i+32] in raw['text'] for i in range(0,len(text)-31,32)) < 4:
            raise ValueError('Unverified patient mapping')
        predictions = [p for p in row['predictions'] if p['model_version']==teacher]
        if len(predictions)!=1 or not predictions[0]['result']:
            raise ValueError('Expected one nonempty teacher prediction')
        group = patients.setdefault(str(patient), len(patients)+1)
        tasks.append(dict(id=key, project='gpt', data=dict(text=text,patient_group_id=group),
                          annotations=[dict(id=1,completed_by=teacher,result=predictions[0]['result'])]))
    out.mkdir(parents=True, exist_ok=False)
    return prepare_views(tasks,sources,dict(mapping='T number indexes retained rows, one based',teacher=teacher),
                         [],load_double_annotation_schema(schema_path),schema_path,out,seed,teacher=teacher)
