import json
from pathlib import Path
import tempfile
import unittest

from emr_annotation.annotation_analysis.annotation_timing import analyse, ranks, histogram, LENGTH_BINS, correlation


class AnnotationTimingTests(unittest.TestCase):
    def exports(self, directory, times=(30., 90.), name='project-1-a.json', text='虚构文本'):
        task = {'project': 1, 'id': 2, 'data': {'text': text}, 'annotations': [
            {'id': i, 'completed_by': i, 'lead_time': value, 'result': [], 'was_cancelled': False}
            for i, value in enumerate(times, 10)]}
        path = Path(directory)/name
        path.write_text(json.dumps([task], ensure_ascii=False), encoding='utf-8')
        return path

    def test_duplicate_containers_do_not_double_count_time(self):
        with tempfile.TemporaryDirectory() as directory:
            a = self.exports(directory)
            b = self.exports(directory, name='project-1-b.json')
            result = analyse([a, b])
            self.assertEqual(result['summary']['unique_tasks'], 1)
            self.assertEqual(result['summary']['duplicate_export_task_rows_removed'], 1)
            self.assertEqual(result['summary']['valid_annotation_times'], 2)
            self.assertEqual(result['case_rows'][0]['paired_mean_seconds'], 60.)
            self.assertNotIn('text', result['case_rows'][0])

    def test_changed_metadata_time_is_excluded_not_latest_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            a = self.exports(directory)
            b = self.exports(directory, (40., 90.), name='project-1-b.json')
            result = analyse([a, b])
            self.assertEqual(result['summary']['unique_tasks'], 1)
            self.assertEqual(result['summary']['timing_version_conflicts'], 1)
            self.assertEqual(result['summary']['valid_annotation_times'], 1)
            self.assertIsNone(result['case_rows'][0]['paired_mean_seconds'])

    def test_invalid_time_does_not_become_zero(self):
        for value in (None, 0, -1, True, float('inf')):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                result = analyse([self.exports(directory, (value, 90.))])
                self.assertEqual(result['summary']['valid_annotation_times'], 1)
                self.assertIsNone(result['case_rows'][0]['paired_mean_seconds'])

    def test_rank_ties_and_exclusive_bin_boundaries(self):
        self.assertEqual(ranks([20, 10, 20]), [2.5, 1., 2.5])
        self.assertEqual(correlation([1, 2, 3], [2, 4, 6]), 1.)
        counts = histogram([499, 500, 999, 1000, 10000], LENGTH_BINS)
        self.assertEqual([r['count'] for r in counts], [1, 2, 1, 0, 0, 1])


if __name__ == '__main__':
    unittest.main()
