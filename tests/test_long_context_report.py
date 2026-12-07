"""Fictional paired-scoring checks; imports must stay independent of ML runtimes."""
import unittest

from emr_annotation.evaluation.long_context_report import entity_counts, paired_bootstrap


class LongContextReportTests(unittest.TestCase):
    def test_exact_boundary_label_and_duplicate_counts(self):
        entity=dict(start=0,end=2,label='fictional_label')
        reference=dict(task_id='fictional_case',text='甲乙丙',entities=[entity])
        prediction=dict(task_id='fictional_case',text='甲乙丙',entities=[entity,entity,dict(start=0,end=3,label='fictional_label')])
        self.assertEqual(entity_counts(reference,prediction),(1,2,0))

    def test_bootstrap_resamples_patients_instead_of_cases(self):
        entity=dict(start=0,end=1,label='fictional_label')
        reference=[dict(task_id=str(i),patient_id='fictional_patient',text='甲',entities=[entity]) for i in range(3)]
        before=[dict(task_id=str(i),text='甲',entities=[]) for i in range(3)]
        after=[dict(task_id=str(i),text='甲',entities=[entity]) for i in range(3)]
        report=paired_bootstrap(reference,before,after,iterations=100)
        self.assertEqual(report['patient_groups'],1)
        self.assertEqual(report['delta_f1_interval_95'],[1.,1.])

    def test_identical_predictions_have_zero_paired_difference(self):
        entity=dict(start=0,end=1,label='fictional_label')
        rows=[dict(task_id=str(i),patient_id=str(i),text='甲',entities=[entity]) for i in range(3)]
        self.assertEqual(paired_bootstrap(rows,rows,rows,iterations=100)['delta_f1_interval_95'],[0.,0.])


if __name__=='__main__':
    unittest.main()
