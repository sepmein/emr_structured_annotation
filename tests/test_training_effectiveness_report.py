import unittest
from emr_annotation.evaluation.training_effectiveness_report import error_counts, rate


class TrainingEffectivenessReportTests(unittest.TestCase):
    def test_unknown_attribute_is_not_a_zero_rate(self):
        self.assertIsNone(rate(0,0))
        self.assertEqual(rate(0,3),0)

    def test_error_domains_do_not_share_denominators(self):
        rows=[dict(domain='entity',direction='fp',category_name='同标签范围错误',count=2),
              dict(domain='entity',direction='fn',category_name='同标签范围错误',count=3),
              dict(domain='attribute',direction='error',category_name='同标签范围错误',count=19)]
        self.assertEqual(error_counts({'error_categories':rows}),
                         {('fp','同标签范围错误'):2,('fn','同标签范围错误'):3})


if __name__=='__main__':
    unittest.main()
