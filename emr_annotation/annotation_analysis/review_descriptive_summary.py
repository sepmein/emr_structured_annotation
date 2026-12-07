"""Read-only descriptive review outcomes; all case-derived content stays in output."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from emr_annotation.annotation_analysis.human_reference_statistics import normalized_annotation, overlap, read
from emr_annotation.training_data.schema_multitask import sha256, write_json


def build(review_dir, freeze_dir, statistics_path, output_dir):
    freeze_dir, review_dir = Path(freeze_dir), Path(review_dir)
    manifest = read(freeze_dir / 'freeze_manifest.json')
    for name, digest in manifest['outputs'].items():
        if sha256(freeze_dir / name) != digest:
            raise ValueError('Frozen file changed: ' + name)
    reference = read(freeze_dir / 'reference.json')
    export = read(freeze_dir / 'reviewed_export.json')
    statistics = read(statistics_path)
    index = read(review_dir / 'index.json')
    if manifest['bundle_id'] != export['bundle_id'] or export['bundle_id'] != index['bundle_id']:
        raise ValueError('Review source bundles differ')
    records = {r['task_id']: r for r in export['records']}
    if len(records) != len(export['records']) or len({r['task_id'] for r in reference}) != len(reference):
        raise ValueError('Duplicate case IDs')
    if set(records) != {r['task_id'] for r in reference}:
        raise ValueError('Reference/export cases differ')
    sources = {str((freeze_dir / 'freeze_manifest.json').resolve()): sha256(freeze_dir / 'freeze_manifest.json'),
               str(Path(statistics_path).resolve()): sha256(statistics_path),
               str((review_dir / 'index.json').resolve()): sha256(review_dir / 'index.json')}
    sources.update({str((freeze_dir / name).resolve()): digest for name, digest in manifest['outputs'].items()})
    statuses, point_states, modifications = Counter(), Counter(), Counter()
    categories = ['属性', '实体', '关系', '病例判断']
    category_cases = defaultdict(set)
    modified_cases, omitted_cases = set(), set()
    final_classes, comparisons = Counter(), Counter()
    omitted_mentions = 0
    candidates, ledger = [], []
    entity_count = relation_count = 0
    for final in reference:
        tid = final['task_id']
        path = review_dir / 'cases' / (tid + '.json')
        source = read(path)
        sources[str(path.resolve())] = sha256(path)
        if source['sample']['text_sha256'] != final['text_sha256'] or sha256_text(final['text']) != final['text_sha256']:
            raise ValueError('Case text/source mismatch: ' + tid)
        doc = records[tid]['document']
        if doc['candidate']['case_decision'] != final['case_decision']:
            raise ValueError('Export/reference classification mismatch: ' + tid)
        if doc['point_reviews'] != final['human_point_reviews']:
            raise ValueError('Export/reference review points mismatch: ' + tid)
        statuses[doc['case_status']] += 1
        points = {p['id']: p for p in source['points']}
        if len(points) != len(source['points']) or set(points) != set(final['human_point_reviews']):
            raise ValueError('Missing or duplicate review point: ' + tid)
        for pid, review in final['human_point_reviews'].items():
            point_states[review['status']] += 1
            if review['status'] != 'modified':
                continue
            point = points[pid]
            kind = point['kind']
            if kind == 'choices':
                group = '病例判断' if point['original']['from_name'] == 'case_decision' else '属性'
            elif kind == 'attribute_final':
                group = '属性'
            elif kind in ('labels', 'entity_added'):
                group = '实体'
            elif kind in ('relation', 'relation_final'):
                group = '关系'
            else:
                raise ValueError('Unknown modified point kind: ' + kind)
            modifications[group] += 1
            category_cases[group].add(tid)
            modified_cases.add(tid)
            ledger.append(dict(task_id=tid, point_id=pid, source_kind=kind, category=group))
        anns = source['annotations']
        if len(anns) != 2 or anns[0]['annotator'] == anns[1]['annotator']:
            raise ValueError('Expected two distinct original annotations')
        originals = [normalized_annotation(a) for a in anns]
        ca, cb = originals[0][1], originals[1][1]
        if ca is None or cb is None:
            raise ValueError('Missing original classification: ' + tid)
        final_classes[final['case_decision']] += 1
        if ca == cb:
            comparisons['original_agree'] += 1
            if ca != final['case_decision']:
                comparisons['agree_changed'] += 1
                if ca == '非目标' and final['case_decision'] == '目标病例信号':
                    focus = next((e for e in final['entities'] if e['label'] == '肺炎诊断'
                                  and e['attributes'].get('finding_context') == 'known_present'
                                  and e['attributes'].get('temporality') == 'current'), None)
                    if focus:
                        candidates.append(dict(task_id=tid, original=ca, final=final['case_decision'],
                                               focus=focus['text'], start=focus['start'], end=focus['end'],
                                               rule=final['case_rule'], retained_reason=final['case_reason'],
                                               reviewer_note=final.get('human_review_note', ''),
                                               reason_provenance='Retained draft reason, not an independent expert explanation'))
        else:
            comparisons['original_disagree'] += 1
            comparisons['final_outside_both'] += final['case_decision'] not in (ca, cb)
        for entity in final['entities']:
            if not any(overlap(entity, e) for entities, _ in originals for e in entities):
                omitted_mentions += 1
                omitted_cases.add(tid)
        entity_count += len(final['entities'])
        relation_count += len(final['relations'])
    if dict(point_states) != statistics['point_statuses']:
        raise ValueError('Point totals differ from existing statistics')
    if comparisons['original_agree'] != statistics['case_agreement']['agree']:
        raise ValueError('Original agreement differs from existing statistics')
    if omitted_mentions != statistics['both_people_omitted_mentions']:
        raise ValueError('Joint omissions differ from existing statistics')
    if len(reference) != manifest['cases'] or sum(point_states.values()) != manifest['points']:
        raise ValueError('Freeze totals do not reconcile')
    if sum(modifications.values()) != point_states['modified'] or not candidates:
        raise ValueError('Missing modification categories or traceable example')
    if any(status != 'approved' for status in statuses):
        raise ValueError('This frozen reference contains unconfirmed cases')
    result = dict(stage='annotation_analysis', created_at=datetime.now(timezone.utc).isoformat(),
                  reference_status=statistics['reference_status'], expert_signed=manifest['expert_signed'],
                  totals=dict(cases=len(reference), review_scope_cases=len(index['cases']),
                              projects=len({r['project'] for r in reference}), confirmed=statuses['approved'],
                              unconfirmed=len(index['cases'])-len(reference), points=sum(point_states.values()),
                              entities=entity_count, positive_relations=relation_count,
                              modified_points=point_states['modified'], modified_cases=len(modified_cases),
                              both_omitted_mentions=omitted_mentions, both_omitted_cases=len(omitted_cases)),
                  point_statuses=dict(point_states), case_decisions=dict(final_classes),
                  case_comparison=dict(comparisons),
                  modifications=[dict(category=k, points=modifications[k], cases=len(category_cases[k])) for k in categories],
                  example=sorted(candidates, key=lambda x: x['task_id'])[0],
                  definitions=dict(modifications='Human modified point statuses against the AI adjudication draft; linked or cascading points are not independent errors',
                                   case_comparison='Each original pair versus the frozen final case classification; agreements are checked as well as disagreements',
                                   joint_omission='Final reference entity with no span overlap in either original annotation; includes draft supplementation, not all manual additions',
                                   chart='Unique case IDs within each modification category; categories overlap',
                                   class_pending='A clinical classification, distinct from the review workflow status',
                                   relations='Positive reference edges only; no full relation accuracy claim'),
                  sources=sources, freeze_created_at=manifest['created_at'],
                  code_sha256=sha256(Path(__file__)), code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  working_tree=subprocess.check_output(['git','status','--porcelain'],text=True),
                  validation=dict(frozen_hashes=True, paired_originals=True, point_totals_reconciled=True,
                                  agreement_reconciled=True, joint_omissions_reconciled=True))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'summary.json', result)
    write_json(out / 'modification_ledger.json', ledger)
    print(json.dumps({k: result[k] for k in ('totals','case_comparison','modifications')},ensure_ascii=False))
    return result


def sha256_text(text):
    import hashlib
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('review-dir','freeze-dir','statistics-path','output-dir'):
        p.add_argument('--'+name,type=Path,required=True)
    a = p.parse_args()
    build(a.review_dir,a.freeze_dir,a.statistics_path,a.output_dir)


if __name__ == '__main__':
    main()
