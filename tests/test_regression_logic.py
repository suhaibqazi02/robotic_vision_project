import unittest

from vision_pipeline import compare_metrics, detection_event, recommended_action_for_class, regression_status


class RegressionLogicTests(unittest.TestCase):
    def test_opened_door_recommendation(self):
        self.assertEqual(recommended_action_for_class("Opened Door"), "close the door")

    def test_detection_event_contains_summary(self):
        event = detection_event("12:00:00", "chair", 0.81, 0.25)
        self.assertTrue(event["accepted"])
        self.assertIn("recommended action", event["decision_summary"].lower())

    def test_compare_metrics_passes_when_within_tolerance(self):
        current = {"precision": 0.82, "recall": 0.74, "map50": 0.77, "map50_95": 0.55, "fitness": 0.69}
        baseline = {"precision": 0.81, "recall": 0.73, "map50": 0.76, "map50_95": 0.54, "fitness": 0.68}
        checks = compare_metrics(current=current, baseline=baseline)
        self.assertTrue(regression_status(checks)["passed"])

    def test_compare_metrics_flags_drop_beyond_tolerance(self):
        current = {"precision": 0.70, "recall": 0.60, "map50": 0.65, "map50_95": 0.45, "fitness": 0.50}
        baseline = {"precision": 0.90, "recall": 0.82, "map50": 0.84, "map50_95": 0.62, "fitness": 0.72}
        checks = compare_metrics(current=current, baseline=baseline)
        status = regression_status(checks)
        self.assertFalse(status["passed"])
        self.assertTrue(status["failed_metrics"])


if __name__ == "__main__":
    unittest.main()

