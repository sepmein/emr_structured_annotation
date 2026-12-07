"""Descriptive Label Studio lead-time and exact-text-length analysis.

Uses the existing submitted-content integration policy. Never reads model
answers, edits the original exports, or interprets lead_time as active labour.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

from emr_annotation.annotation_analysis.trial_batch import integrate


def quantile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    low = int(index)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (index - low)


def ranks(values):
    result = [0.] * len(values)
    ordered = sorted(range(len(values)), key=values.__getitem__)
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and values[ordered[stop]] == values[ordered[start]]:
            stop += 1
        value = (start + 1 + stop) / 2
        for i in ordered[start:stop]:
            result[i] = value
        start = stop
    return result


def correlation(x, y):
    if len(x) < 2 or len(x) != len(y):
        return None
    mx, my = statistics.mean(x), statistics.mean(y)
    denominator = math.sqrt(sum((v - mx) ** 2 for v in x) * sum((v - my) ** 2 for v in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / denominator if denominator else None


LENGTH_BINS = [(0, 500, '<500'), (500, 1000, '500–999'), (1000, 2000, '1000–1999'),
               (2000, 5000, '2000–4999'), (5000, 10000, '5000–9999'), (10000, math.inf, '≥10000')]
TIME_BINS = [(0, 60, '<1分钟'), (60, 180, '1–3分钟'), (180, 600, '3–10分钟'),
             (600, 1800, '10–30分钟'), (1800, 3600, '30–60分钟'), (3600, math.inf, '≥60分钟')]


def histogram(values, bins):
    return [{'label': name, 'count': sum(low <= v < high for v in values)} for low, high, name in bins]


def analyse(paths):
    tasks, sources, lineage, blocked = integrate(paths)
    versions = defaultdict(set)
    for path in paths:
        for task in json.loads(Path(path).read_text(encoding='utf-8-sig')):
            for annotation in task.get('annotations', []):
                key = (str(task.get('project')), str(task.get('id')), str(annotation.get('id')))
                versions[key].add(json.dumps(annotation.get('lead_time'), sort_keys=True))
    conflicts = {key for key, values in versions.items() if len(values) > 1}
    records, annotation_rows, timing_excluded = [], [], []
    for task in tasks:
        key = f"p{task['project']}_t{task['id']}"
        text = task['data']['text']
        times = []
        for annotation in task['annotations']:
            if annotation.get('was_cancelled'):
                continue
            value = annotation.get('lead_time')
            conflict = (str(task['project']), str(task['id']), str(annotation['id'])) in conflicts
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0 and not conflict
            annotation_rows.append({'task_id': key, 'annotation_id': annotation['id'], 'characters': len(text),
                                    'lead_time_seconds': value if valid else None, 'valid': valid,
                                    'timing_version_conflict': conflict})
            if valid:
                times.append(value)
        paired = len(times) == 2
        records.append({'task_id': key, 'project': task['project'], 'characters': len(text),
                        'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
                        'valid_annotation_times': len(times),
                        'paired_mean_seconds': statistics.mean(times) if paired else None,
                        'paired_sum_seconds': sum(times) if paired else None})
        if not paired:
            timing_excluded.append(key)
    valid = [r for r in records if r['paired_mean_seconds'] is not None]
    x, y = [r['characters'] for r in valid], [r['paired_mean_seconds'] for r in valid]
    length_groups = []
    for low, high, name in LENGTH_BINS:
        selected = [r['paired_mean_seconds'] for r in valid if low <= r['characters'] < high]
        length_groups.append({'label': name, 'paired_cases': len(selected), 'median_seconds': quantile(selected, .5), 'p95_seconds': quantile(selected, .95)})
    leads = [r['lead_time_seconds'] for r in annotation_rows if r['valid']]
    summary = {'source_files': len(sources), 'export_task_rows': sum(s['task_rows'] for s in sources),
               'unique_tasks': len(tasks), 'duplicate_export_task_rows_removed': sum(s['task_rows'] for s in sources) - len(lineage),
               'blocked_tasks': len(blocked), 'annotations': len(annotation_rows), 'valid_annotation_times': len(leads),
               'paired_timed_cases': len(valid), 'timing_excluded_cases': len(timing_excluded),
               'timing_version_conflicts': len(conflicts), 'length_median_chars': quantile([r['characters'] for r in records], .5),
               'length_p95_chars': quantile([r['characters'] for r in records], .95),
               'annotation_median_seconds': quantile(leads, .5), 'annotation_p95_seconds': quantile(leads, .95),
               'paired_mean_median_seconds': quantile(y, .5), 'paired_mean_p95_seconds': quantile(y, .95),
               'annotation_under_10_seconds': sum(v < 10 for v in leads),
               'annotation_over_1_hour': sum(v >= 3600 for v in leads),
               'pearson_case_length_vs_paired_mean': correlation(x, y),
               'spearman_case_length_vs_paired_mean': correlation(ranks(x), ranks(y))}
    return {'summary': summary, 'case_rows': records, 'annotation_rows': annotation_rows,
            'length_histogram': histogram([r['characters'] for r in records], LENGTH_BINS),
            'annotation_time_histogram': histogram(leads, TIME_BINS), 'length_group_timing': length_groups,
            'sources': sources, 'source_lineage': lineage, 'blocked': blocked, 'timing_excluded': timing_excluded,
            'scope': 'Descriptive recorded lead_time; not active time, not manual-vs-assisted effectiveness, no causal inference. Case correlation uses one mean per fully timed two-person pair.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob('project-*.json'))
    if args.output_dir.exists():
        parser.error('Output must be a new run directory')
    result = analyse(paths)
    result['created_at_utc'] = datetime.now(timezone.utc).isoformat()
    result['code_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    result['working_tree'] = subprocess.check_output(['git', 'status', '--porcelain'], text=True)
    result['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True)
    (args.output_dir/'annotation_timing.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tasks, _, _, _ = integrate(paths)
    inputs = [{'task_id': f"p{r['project']}_t{r['id']}", 'text': r['data']['text']} for r in tasks]
    (args.output_dir/'tasks_for_benchmark.json').write_text(json.dumps(inputs, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    receipt = {'stage': 'annotation_analysis', 'status': 'completed',
               'created_at_utc': result['created_at_utc'], 'parameters': {'input_dir': str(args.input_dir.resolve()), 'output_dir': str(args.output_dir.resolve())},
               'code_commit': result['code_commit'], 'working_tree': result['working_tree'], 'code_sha256': result['code_sha256'],
               'sources': result['sources'], 'validation': {'blocked_tasks': len(result['blocked']), 'timing_excluded_cases': len(result['timing_excluded'])},
               'outputs': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output_dir.iterdir() if p.is_file()}}
    (args.output_dir/'annotation_timing_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    main()
