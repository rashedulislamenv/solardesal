"""Tests of the multi-criteria comparison."""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from solardesal.compare import parse_problem, rank_options, topsis_scores, weighted_sum_scores

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

# Hand-checkable case: criterion c1 is a benefit, c2 is a cost, equal weights.
#        c1  c2
#   A     3   4
#   B     4   3
#   C     0   0
MATRIX = [[3.0, 4.0], [4.0, 3.0], [0.0, 0.0]]
WEIGHTS = [0.5, 0.5]
DIRECTIONS = ["benefit", "cost"]

PROBLEM_JSON = {
    "criteria": [
        {"name": "c1", "direction": "benefit", "weight": 0.5},
        {"name": "c2", "direction": "cost", "weight": 0.5},
    ],
    "options": [
        {"name": "A", "values": {"c1": 3, "c2": 4}},
        {"name": "B", "values": {"c1": 4, "c2": 3}},
        {"name": "C", "values": {"c1": 0, "c2": 0}},
    ],
}


class TopsisTests(unittest.TestCase):
    def test_hand_computed_closeness(self):
        # Column norms are sqrt(9 + 16) = 5, so r = [[.6, .8], [.8, .6], [0, 0]] and
        # v = [[.3, .4], [.4, .3], [0, 0]]. Ideal = (.4, 0), anti-ideal = (0, .4).
        # A: D+ = sqrt(.01 + .16), D- = .3      -> C = .3 / (.3 + sqrt(.17))
        # B: D+ = .3, D- = sqrt(.16 + .01)      -> C = sqrt(.17) / (.3 + sqrt(.17))
        # C: D+ = .4, D- = .4                   -> C = .5
        root = math.sqrt(0.17)
        expected = [0.3 / (0.3 + root), root / (0.3 + root), 0.5]
        np.testing.assert_allclose(topsis_scores(MATRIX, WEIGHTS, DIRECTIONS), expected, atol=1e-12)
        np.testing.assert_allclose(expected, [0.42116, 0.57884, 0.5], atol=1e-5)

    def test_dominant_option_scores_one(self):
        scores = topsis_scores([[10.0, 1.0], [5.0, 2.0]], [1.0, 1.0], ["benefit", "cost"])
        np.testing.assert_allclose(scores, [1.0, 0.0], atol=1e-12)

    def test_weight_scale_does_not_matter(self):
        a = topsis_scores(MATRIX, [1.0, 1.0], DIRECTIONS)
        b = topsis_scores(MATRIX, [7.0, 7.0], DIRECTIONS)
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_identical_options_tie(self):
        scores = topsis_scores([[1.0, 2.0], [1.0, 2.0]], [1.0, 1.0], DIRECTIONS)
        np.testing.assert_allclose(scores, [0.5, 0.5])

    def test_zero_weight_criterion_is_ignored(self):
        scores = topsis_scores(MATRIX, [1.0, 0.0], DIRECTIONS)
        # only c1 (benefit) counts: B best, C worst, A at 0.6 / 0.8
        np.testing.assert_allclose(scores, [0.75, 1.0, 0.0], atol=1e-12)


class WeightedSumTests(unittest.TestCase):
    def test_hand_computed_scores(self):
        # c1 (benefit) min-max: .75, 1, 0;  c2 (cost) min-max: 0, .25, 1
        np.testing.assert_allclose(
            weighted_sum_scores(MATRIX, WEIGHTS, DIRECTIONS), [0.375, 0.625, 0.5], atol=1e-12
        )

    def test_constant_criterion(self):
        scores = weighted_sum_scores([[1.0, 5.0], [2.0, 5.0]], [1.0, 1.0], ["benefit", "cost"])
        np.testing.assert_allclose(scores, [0.5, 1.0])


class ProblemTests(unittest.TestCase):
    def test_ranking_table(self):
        table = rank_options(parse_problem(PROBLEM_JSON))
        self.assertEqual(list(table["option"]), ["B", "C", "A"])
        self.assertEqual(list(table["topsis_rank"]), [1, 2, 3])
        self.assertEqual(list(table["weighted_sum_rank"]), [1, 2, 3])

    def test_weight_override(self):
        problem = parse_problem(PROBLEM_JSON).with_weights({"c1": 0.0, "c2": 1.0})
        table = rank_options(problem)
        # only the cost criterion counts, so C (cost 0) wins and A (cost 4) is last
        self.assertEqual(list(table["option"]), ["C", "B", "A"])
        with self.assertRaisesRegex(ValueError, "unknown criteria"):
            parse_problem(PROBLEM_JSON).with_weights({"nope": 1.0})

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "benefit"):
            topsis_scores(MATRIX, WEIGHTS, ["benefit", "maximise"])
        with self.assertRaisesRegex(ValueError, "non-negative"):
            topsis_scores(MATRIX, [1.0, -1.0], DIRECTIONS)
        with self.assertRaisesRegex(ValueError, "greater than zero"):
            topsis_scores(MATRIX, [0.0, 0.0], DIRECTIONS)
        with self.assertRaisesRegex(ValueError, "at least two options"):
            topsis_scores([[1.0, 2.0]], WEIGHTS, DIRECTIONS)
        broken = json.loads(json.dumps(PROBLEM_JSON))
        del broken["options"][1]["values"]["c2"]
        with self.assertRaisesRegex(ValueError, "no value for: c2"):
            parse_problem(broken)
        broken = json.loads(json.dumps(PROBLEM_JSON))
        broken["options"][0]["values"]["c1"] = "high"
        with self.assertRaisesRegex(ValueError, "must be a number"):
            parse_problem(broken)

    def test_shipped_example_is_valid(self):
        data = json.loads((EXAMPLES / "technology_options.json").read_text(encoding="utf-8"))
        table = rank_options(parse_problem(data))
        self.assertEqual(len(table), 3)
        self.assertTrue(table["topsis_closeness"].between(0.0, 1.0).all())


if __name__ == "__main__":
    unittest.main()
