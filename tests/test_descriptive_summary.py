import json
from pathlib import Path
import tempfile
import unittest

from emr_annotation.annotation_analysis.descriptive_summary import summarise


class DescriptiveSummaryTests(unittest.TestCase):
    def setUp(self):
        self.schema = Path(__file__).resolve().parents[1] / 'label_studio/pneumonia_config.xml'

    def fixture(self):
        # Fictional text only. Two independent submissions remain separate counts.
        result = [
            {'type': 'labels', 'id': 'r1', 'from_name': 'symptons_labels',
             'value': {'labels': ['发热'], 'start': 0, 'end': 2, 'text': '发热'}},
            {'type': 'choices', 'id': 'r1', 'from_name': 'finding_context',
             'value': {'choices': ['known_present']}},
            {'type': 'choices', 'from_name': 'case_decision',
             'value': {'choices': ['信息不足']}},
            {'type': 'relation', 'from_id': 'r1', 'to_id': 'r1'},
        ]
        return {'project': 100, 'id': 10, 'data': {'text': '发热'},
                'annotations': [{'id': i, 'completed_by': i, 'result': result} for i in (1, 2)]}

    def test_duplicate_snapshot_and_both_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ('a.json', 'b.json'):
                p = Path(tmp) / name
                p.write_text(json.dumps([self.fixture()]), encoding='utf-8')
                paths.append(p)
            s = summarise(paths, self.schema)
        self.assertEqual(s['totals']['records'], 1)
        self.assertEqual(s['totals']['annotation_person_times'], 2)
        self.assertEqual(s['totals']['entity_annotations'], 2)
        self.assertEqual(s['totals']['attribute_entries'], 2)
        self.assertEqual(s['totals']['result_records'], 8)
        self.assertEqual(s['totals']['duplicate_export_task_rows_removed'], 1)
        self.assertEqual(s['attribute_values'][0]['value'], '明确存在')
        self.assertEqual(s['attribute_values'][0]['share'], 1.0)

    def test_cancelled_submission_is_not_workload(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self.fixture()
            cancelled = dict(task['annotations'][0], id=3, completed_by=3, was_cancelled=True)
            task['annotations'].append(cancelled)
            p = Path(tmp) / 'a.json'
            p.write_text(json.dumps([task]), encoding='utf-8')
            s = summarise([p], self.schema)
        self.assertEqual(s['totals']['annotation_person_times'], 2)
        self.assertEqual(s['totals']['annotator_accounts'], 2)
        self.assertEqual(s['totals']['entity_annotations'], 2)

    def test_changed_submission_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in (0, 1):
                task = self.fixture()
                if i:
                    task['annotations'][0]['result'][1]['value']['choices'] = ['unknown']
                p = Path(tmp) / f'{i}.json'
                p.write_text(json.dumps([task]), encoding='utf-8')
                paths.append(p)
            with self.assertRaisesRegex(ValueError, 'blocked'):
                summarise(paths, self.schema)


if __name__ == '__main__':
    unittest.main()
