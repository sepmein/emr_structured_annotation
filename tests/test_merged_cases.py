import unittest

from emr_annotation.training_data.merged_cases import match_row, normalized


class OctoberMappingTests(unittest.TestCase):
    def test_ambiguous_mapping_is_skipped(self):
        text = '虚构文本' * 50
        rows = [{'text': text+'甲'}, {'text':text+'乙'}]
        self.assertIsNone(match_row(text,rows))
        self.assertIs(match_row(text,rows[:1]),rows[0])
        self.assertIs(match_row(text+'乙',rows),rows[1])
        self.assertIsNone(match_row('另一段文字',rows))

    def test_whitespace_is_only_removed_for_comparison(self):
        self.assertEqual(normalized('虚构\n 文本'), '虚构文本')
