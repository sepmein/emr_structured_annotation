"""Aggregate submitted trial annotations without choosing a clinical reference.

Uses the existing snapshot integration contract. The XML is used for display
names only; it is not evidence of the historical projects' configuration.
Outputs contain counts and provenance, never clinical text or patient IDs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from emr_annotation.annotation.schema import load_export_schema
from .trial_batch import FIELD_NAMES, integrate

ROOT = Path(__file__).resolve().parents[2]
GROUP_NAMES = {
    'symptons_labels': '症状及治疗', 'diagnosis_labels': '诊断',
    'epidemics_labels': '流行病学关联', 'time_labels': '时间表达',
    'measure_entities': '测量实体', 'measure_labels': '测量值及单位',
    'pathogen': '病毒', 'bacteria': '细菌', 'other_pathogen': '其他病原体',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarise(paths, display_schema):
    tasks, sources, lineage, blocked = integrate(paths)
    if blocked:
        raise ValueError(f'{len(blocked)} tasks blocked by snapshot integration; no silent exclusions')
    choices = load_export_schema(display_schema)['choices']
    groups, labels, cases, users, types = Counter(), Counter(), Counter(), set(), Counter()
    attrs, raw_attrs = defaultdict(Counter), defaultdict(Counter)
    diagnostics = Counter()
    annotation_count = 0
    for task in tasks:
        for ann in task['annotations']:
            if ann.get('was_cancelled'):
                continue
            annotation_count += 1
            users.add(str(ann['completed_by']))
            regions = {r.get('id') for r in ann['result'] if r.get('type') == 'labels'}
            seen_attr = set()
            for r in ann['result']:
                kind, field, value = r.get('type'), r.get('from_name'), r.get('value', {})
                types[kind] += 1
                if kind == 'labels':
                    for label in value.get('labels', []):
                        groups[field] += 1
                        labels[label] += 1
                    if len(value.get('labels', [])) != 1:
                        diagnostics['entity_result_not_single_label'] += 1
                elif kind == 'choices':
                    vals = value.get('choices', [])
                    if len(vals) != 1:
                        diagnostics['choice_result_not_single_value'] += 1
                    rule = choices.get(field, {})
                    mapped = [rule.get('value_map', {}).get(v, v) for v in vals]
                    if field == 'case_decision':
                        cases.update(mapped)
                    else:
                        raw_attrs[field].update(vals)
                        attrs[field].update(mapped)
                        if r.get('id') not in regions:
                            diagnostics['attribute_without_entity_region'] += 1
                        slot = (r.get('id'), field)
                        if slot in seen_attr:
                            diagnostics['duplicate_attribute_slot'] += 1
                        seen_attr.add(slot)
                elif kind == 'relation':
                    diagnostics['typed_relations' if r.get('labels') else 'untyped_relations'] += 1
                else:
                    diagnostics['unknown_result_type'] += 1
    field_rows = [{'field': f, 'name': FIELD_NAMES.get(f, f), 'count': sum(attrs[f].values())}
                  for f in FIELD_NAMES]
    value_rows = [{'field': f, 'field_name': FIELD_NAMES.get(f, f), 'value': v,
                   'count': n, 'denominator': sum(counter.values()),
                   'share': n / sum(counter.values())}
                  for f, counter in attrs.items() for v, n in counter.items()]
    group_rows = [{'control': g, 'name': GROUP_NAMES.get(g, g), 'count': n}
                  for g, n in sorted(groups.items(), key=lambda x: (-x[1], x[0]))]
    label_rows = [{'label': l, 'count': n}
                  for l, n in sorted(labels.items(), key=lambda x: (-x[1], x[0]))]
    totals = {'source_files': len(sources), 'projects': len({t['project'] for t in tasks}),
              'records': len(tasks), 'annotation_person_times': annotation_count,
              'annotator_accounts': len(users), 'entity_annotations': sum(labels.values()),
              'observed_entity_labels': len(labels), 'attribute_entries': sum(r['count'] for r in field_rows),
              'case_decisions': sum(cases.values()), 'relations': types['relation'],
              'result_records': sum(types.values()),
              'duplicate_export_task_rows_removed': sum(s['task_rows'] for s in sources) - len(lineage)}
    assert sum(r['count'] for r in group_rows) == totals['entity_annotations']
    assert sum(r['count'] for r in value_rows) == totals['attribute_entries']
    assert (totals['entity_annotations'] + totals['attribute_entries'] + totals['case_decisions']
            + totals['relations']) == totals['result_records']
    return {'totals': totals, 'entity_groups': group_rows, 'entity_labels': label_rows,
            'attribute_fields': field_rows, 'attribute_values': value_rows,
            'raw_attribute_values': dict(raw_attrs), 'case_decisions': dict(cases),
            'diagnostics': dict(diagnostics), 'sources': sources, 'lineage': lineage,
            'display_schema': {'path': str(Path(display_schema).resolve()), 'sha256': sha256(display_schema),
                               'role': 'display aliases only; historical project XML unverified'},
            'definitions': {
                'annotation_person_times': 'One noncancelled submitted annotation per account and task. Not clicks or edit events.',
                'entity_annotations': 'Every saved entity label instance in both original annotations; no within-annotation merging.',
                'attribute_entries': 'Every saved region Choices record, excluding case_decision. This dataset has single values.',
                'attribute_share': 'Value count / all saved values in that field; blank and inapplicable slots are not in denominator.',
                'snapshot_dedup': 'Equal task data and submitted annotation content only; existing integrate contract.',
                'scope': 'Descriptive original annotation content, not adjudicated clinical findings, incidence, accuracy or click activity.',
            }}


def run(input_dir, output_dir, display_schema):
    paths = sorted(Path(input_dir).glob('*.json'))
    summary = summarise(paths, display_schema)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(display_schema, output_dir / 'display_schema.xml')
    (output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    for table in ('entity_groups', 'entity_labels', 'attribute_fields', 'attribute_values'):
        rows = summary[table]
        with (output_dir / f'{table}.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'stage': 'annotation_analysis',
                'batch_id': Path(input_dir).resolve().name, 'run_id': output_dir.name,
                'input_directory': str(Path(input_dir).resolve()), 'sources': summary['sources'],
                'code_version': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'uncommitted_state': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True),
                'parameters': {'display_schema': str(Path(display_schema).resolve()), 'include_both_original_annotations': True},
                'code_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in (
                    Path(__file__), ROOT/'emr_annotation/annotation_analysis/trial_batch.py',
                    ROOT/'emr_annotation/annotation/schema.py')},
                'validation': {'additive_totals_reconciled': True, 'blocked_tasks': 0,
                               'diagnostics': summary['diagnostics'], 'medical_validation': False,
                               'historical_project_schema_verified': False},
                'outputs': {p.name: sha256(p) for p in output_dir.iterdir() if p.is_file()}}
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary['totals'], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--display-schema', type=Path, default=ROOT/'label_studio/pneumonia_config.xml')
    args = parser.parse_args()
    run(args.input_dir, args.output_dir, args.display_schema)


if __name__ == '__main__':
    main()
