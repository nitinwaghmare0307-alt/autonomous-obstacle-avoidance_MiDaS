import unittest

import numpy as np

from obstacle_avoidance.decision import (
    DecisionStabilizer,
    RegionScores,
    calculate_region_scores,
    choose_decision,
    classify_regions,
)


class RegionAnalysisTests(unittest.TestCase):
    def test_calculates_three_region_percentiles(self):
        depth = np.concatenate([
            np.full((6, 3), 0.1),
            np.full((6, 3), 0.5),
            np.full((6, 3), 0.9),
        ], axis=1)
        scores = calculate_region_scores(depth)
        self.assertAlmostEqual(scores.left, 0.1)
        self.assertAlmostEqual(scores.center, 0.5)
        self.assertAlmostEqual(scores.right, 0.9)

    def test_rejects_non_2d_depth_map(self):
        with self.assertRaises(ValueError):
            calculate_region_scores(np.zeros((2, 3, 1)))


class DecisionTests(unittest.TestCase):
    def test_clear_center_means_forward(self):
        scores = RegionScores(0.9, 0.2, 0.9)
        blocked = classify_regions(scores, 0.65)
        self.assertEqual(choose_decision(scores, blocked), "FORWARD")

    def test_both_sides_and_center_blocked_means_stop(self):
        scores = RegionScores(0.9, 0.9, 0.9)
        blocked = classify_regions(scores, 0.65)
        self.assertEqual(choose_decision(scores, blocked), "STOP")

    def test_left_blocked_means_turn_right(self):
        scores = RegionScores(0.8, 0.9, 0.2)
        blocked = classify_regions(scores, 0.65)
        self.assertEqual(choose_decision(scores, blocked), "TURN RIGHT")

    def test_right_blocked_means_turn_left(self):
        scores = RegionScores(0.2, 0.9, 0.8)
        blocked = classify_regions(scores, 0.65)
        self.assertEqual(choose_decision(scores, blocked), "TURN LEFT")

    def test_lower_side_score_is_selected_when_center_blocked(self):
        scores = RegionScores(0.3, 0.9, 0.4)
        blocked = classify_regions(scores, 0.95)
        blocked = {"left": False, "center": True, "right": False}
        self.assertEqual(choose_decision(scores, blocked), "TURN LEFT")


class StabilizerTests(unittest.TestCase):
    def test_requires_consecutive_matching_decisions(self):
        stabilizer = DecisionStabilizer(history_size=3)
        self.assertEqual(stabilizer.update("FORWARD"), "STOP")
        self.assertEqual(stabilizer.update("FORWARD"), "STOP")
        self.assertEqual(stabilizer.update("FORWARD"), "FORWARD")

    def test_stop_clears_history_immediately(self):
        stabilizer = DecisionStabilizer(history_size=2)
        stabilizer.update("TURN LEFT")
        self.assertEqual(stabilizer.update("STOP"), "STOP")
        self.assertEqual(len(stabilizer.history), 0)

    def test_invalid_history_size(self):
        with self.assertRaises(ValueError):
            DecisionStabilizer(history_size=0)


if __name__ == "__main__":
    unittest.main()
