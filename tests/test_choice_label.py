import unittest

from src.utils import extract_choice_label


class ChoiceLabelTest(unittest.TestCase):
    def test_chinese_final_answer_is_extracted(self):
        for output in ("答案选C。", "分析治疗反应。\n\n答案选C。", "最终答案：C。", "答案是 C", "答案选择c。"):
            with self.subTest(output=output):
                self.assertEqual(extract_choice_label(output), "C")

    def test_single_letter_legacy_answers_are_preserved(self):
        for output in ("A", "b.", "C", "d"):
            with self.subTest(output=output):
                self.assertEqual(extract_choice_label(output), output[0].upper())

    def test_chinese_answer_must_be_final_and_unambiguous(self):
        for output in ("答案选C或D。", "答案选C。\n尚未决定", "可能选C。", "C方案可能有效", "", None):
            with self.subTest(output=output):
                self.assertIsNone(extract_choice_label(output))

    def test_option_space_is_enforced(self):
        self.assertIsNone(extract_choice_label("答案选E。"))
        self.assertIsNone(extract_choice_label("答案选C。", ("A", "B")))
        self.assertEqual(extract_choice_label("答案选E。", ("D", "E")), "E")
