import json
import unittest

from lfm_detector.combine.build_submission import build
from lfm_detector.common import SUBMISSIONS
from lfm_detector.pipeline.data import split_student


class BuildSubmissionTest(unittest.TestCase):
    def test_rebuilds_c9_exactly(self):
        with open(SUBMISSIONS / "submission_C9_isolation_tuned.json") as f:
            expected = json.load(f)
        self.assertEqual(build(shrink=0.3, ex=0.8), expected)


class SplitStudentTest(unittest.TestCase):
    def test_gemma4(self):
        text = "<|channel>thought\nhmm<channel|>The answer is 4.<end_of_turn>"
        self.assertEqual(split_student(text), ("hmm", "The answer is 4."))

    def test_gpt_oss(self):
        text = (
            "<|channel|>analysis<|message|>think<|end|>"
            "<|start|>assistant<|channel|>final<|message|>4<|return|>"
        )
        self.assertEqual(split_student(text), ("think", "4"))

    def test_think_tags(self):
        self.assertEqual(split_student("<think>a</think> b"), ("a", "b"))

    def test_truncated_inside_thinking(self):
        self.assertEqual(split_student("<think>still going"), ("still going", ""))

    def test_no_thinking(self):
        self.assertEqual(split_student("just 4<eos>"), ("", "just 4"))


if __name__ == "__main__":
    unittest.main()
