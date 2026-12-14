import unittest
from emr_annotation.training_data.screened_cases import weak_label


class ScreenedCasesTest(unittest.TestCase):
    def test_missing_narrative(self):
        self.assertEqual(weak_label({'text':'项目列表'},'insufficient'),'信息不足')
        self.assertIsNone(weak_label({'text':'项目列表'},'no_signal'))

    def test_exclusion_does_not_imply_negative(self):
        row = dict(text='发热咳嗽2天',emr_activity_info=[dict(chief_complaint='发热咳嗽2天')])
        self.assertIsNone(weak_label(row,'no_signal'))
        self.assertIsNone(weak_label(row,'pathogen'))

    def test_other_visit(self):
        row = dict(text='踝关节复查',emr_activity_info=[dict(chief_complaint='踝关节复查')])
        self.assertEqual(weak_label(row,'no_signal'),'非目标')
        row['text'] += ' 病史同前'
        self.assertIsNone(weak_label(row,'no_signal'))
