import json
from pathlib import Path
import tempfile
import unittest

from emr_annotation.training_data.gpt_predictions import prepare_predictions


class TeacherExportTest(unittest.TestCase):
    def test_teacher_only_and_patient_isolation(self):
        schema = Path(__file__).resolve().parents[1] / 'label_studio/pneumonia_config.xml'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, export = [], []
            for i in range(40):
                text = f'{i:04}' + '虚构样本' * 40
                raw.append(dict(text=text, patient_id=str(i//2)))
                result = dict(type='choices', from_name='case_decision', to_name='chief_complaint_text',
                              value=dict(choices=['非目标']))
                export.append(dict(data=dict(text=text, task_id=f'T{i+1:04}'), predictions=[
                    dict(model_version='student', result=[]), dict(model_version='teacher', result=[result])]))
            for name, value in [('raw',raw),('export',export)]:
                (root/name).write_text(json.dumps(value),encoding='utf8')
            out = root/'prepared'
            audit = prepare_predictions(root/'export',root/'raw',schema,out,'teacher')
            self.assertEqual(audit['support']['case:非目标'],40)
            self.assertEqual(sum(audit['patient_counts'].values()),20)
            with self.assertRaisesRegex(ValueError,'teacher'):
                prepare_predictions(root/'export',root/'raw',schema,root/'invalid','missing')
