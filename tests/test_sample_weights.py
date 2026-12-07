"""Document supervision and class-balance checks on fictional records."""
import unittest
from emr_annotation.training_data.sample_weights import component_scales,balanced_case_weights


class SampleWeightTests(unittest.TestCase):
    def test_entity_and_case_totals_do_not_grow_with_window_count(self):
        for count in (1,4,55):
            entity,case=component_scales(count,True)
            self.assertAlmostEqual(entity*count,1.)
            self.assertAlmostEqual(case*count,1.)

    def test_legacy_entity_total_preserved_but_case_already_normalized(self):
        self.assertEqual(component_scales(4,False),(1.,.25))

    def test_class_weights_use_document_weights_and_no_validation(self):
        rows=[dict(case_decision='common',sample_weight=5.) for _ in range(4)]
        rows.append(dict(case_decision='rare',sample_weight=5.))
        counts,weights=balanced_case_weights(rows,['common','rare'])
        self.assertEqual(counts,[20.,5.])
        self.assertEqual(weights,[.625,2.5])

    def test_missing_labels_and_zero_window_count_rejected(self):
        with self.assertRaises(ValueError):component_scales(0,True)
        with self.assertRaises(ValueError):balanced_case_weights([{}],['a','b'])


if __name__=='__main__':unittest.main()
