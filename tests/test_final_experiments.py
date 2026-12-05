"""
Correctness checks for final_experiments.py (standard library only):
    python -m unittest discover -s tests -v

Every expected value below was worked out by hand and is explained in the
test's docstring.
"""

import importlib.util
import math
import os
import random
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

_spec = importlib.util.spec_from_file_location(
    "final_experiments", os.path.join(PROJECT, "final_experiments.py"))
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

U = fx.UNKNOWN


def one_feature(values_by_class):
    return [([float(x)], c, f"{c}{x}") for c, xs in values_by_class.items() for x in xs]


class TestDiscreteNaiveBayes(unittest.TestCase):

    def setUp(self):
        # Sorted training values 1..6; with 3 equal-frequency bins the cut
        # points are the 2nd and 4th order statistics -> 3 and 5, so the
        # bins are  x < 3 | 3 <= x < 5 | x >= 5.
        self.model = fx.DiscreteNaiveBayes(n_bins=3, alpha=1.0)
        self.model.fit(one_feature({"person": [1, 2], "car": [3, 4], "other": [5, 6]}))

    def test_cut_points(self):
        """Expected: cut points [3, 5] (equal-frequency, 2 values per bin)."""
        self.assertEqual(self.model.cuts, [[3.0, 5.0]])

    def test_laplace_smoothed_posterior(self):
        """x = 1.5 falls in bin 0. Person has both its examples there:
        P(bin0 | person) = (2 + 1) / (2 + 3) = 3/5; car and other have none:
        (0 + 1) / (2 + 3) = 1/5. Priors are equal (1/3), so
        Expected: posteriors exactly 0.6 / 0.2 / 0.2. Smoothing keeps car
        and other above 0 even though they never appeared in that bin."""
        post = self.model.posteriors([1.5])
        self.assertAlmostEqual(post["person"], 0.6, places=12)
        self.assertAlmostEqual(post["car"], 0.2, places=12)
        self.assertAlmostEqual(post["other"], 0.2, places=12)
        label, _ = self.model.predict([1.5], threshold=0.70)
        self.assertEqual(label, U)          # 0.6 < 0.70 -> refuses
        label, _ = self.model.predict([1.5], threshold=0.50)
        self.assertEqual(label, "person")

    def test_value_on_cut_point_goes_to_upper_bin(self):
        """Expected: x = 3 (exactly a cut point) is in bin 1, the car bin."""
        self.assertEqual(self.model.bin_index(0, 3.0), 1)
        self.assertEqual(max(self.model.posteriors([3.0]).items(), key=lambda kv: kv[1])[0],
                         "car")

    def test_tied_values_merge_cut_points(self):
        """Many identical values must not create empty duplicate bins.
        Expected: cuts for [0,0,0,0,0,0,1,2] with 4 bins are [0, 1]."""
        self.assertEqual(fx.DiscreteNaiveBayes.equal_frequency_cuts(
            [0, 0, 0, 0, 0, 0, 1, 2], 4), [0, 1])


class TestMetrics(unittest.TestCase):

    def test_unable_to_identify_is_handled_explicitly(self):
        """truth [person, person, car, other], prediction
        [person, UNABLE, person, other]:
          coverage 3/4, accuracy when answered 2/3, overall 2/4;
          person precision 1/2 (2 called person, 1 right), recall 1/2
          (the refusal counts as a miss); other precision = recall = 1."""
        m = fx.classification_metrics(["person", "person", "car", "other"],
                                      ["person", U, "person", "other"])
        self.assertAlmostEqual(m["coverage"], 0.75)
        self.assertAlmostEqual(m["selective_accuracy"], 2 / 3)
        self.assertAlmostEqual(m["overall_accuracy"], 0.5)
        self.assertAlmostEqual(m["per_class"]["person"]["precision"], 0.5)
        self.assertAlmostEqual(m["per_class"]["person"]["recall"], 0.5)
        self.assertAlmostEqual(m["per_class"]["other"]["f1"], 1.0)
        self.assertAlmostEqual(m["per_class"]["car"]["f1"], 0.0)

    def test_calibration_perfect_and_overconfident(self):
        """A model that says 75% and is right 3 times out of 4 is perfectly
        calibrated: Expected ECE 0. A model that says 100% and is always
        wrong: Expected ECE 1."""
        post = {"person": 0.75, "car": 0.15, "other": 0.10}
        cal = fx.calibration(["person", "person", "person", "car"], [post] * 4)
        self.assertAlmostEqual(cal["ece"], 0.0)
        sure = {"person": 1.0, "car": 0.0, "other": 0.0}
        self.assertAlmostEqual(fx.calibration(["car"] * 5, [sure] * 5)["ece"], 1.0)

    def test_mcnemar_by_hand(self):
        """A right / B wrong on 10 crops, the reverse on 0:
        chi2 = (|10 - 0| - 1)^2 / 10 = 8.1, p = erfc(sqrt(8.1 / 2)) = 0.00443.
        With equal disagreements (5 vs 5) there is no evidence: chi2 = 0.1."""
        a = [True] * 10 + [True] * 20
        b = [False] * 10 + [True] * 20
        t = fx.mcnemar(a, b)
        self.assertEqual((t["a_only"], t["b_only"]), (10, 0))
        self.assertAlmostEqual(t["chi2"], 8.1)
        self.assertAlmostEqual(t["p"], 0.004427, places=5)
        t = fx.mcnemar([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)
        self.assertAlmostEqual(t["chi2"], 0.1)
        self.assertGreater(t["p"], 0.7)

    def test_pick_threshold_is_smallest_meeting_target(self):
        """Confidences 0.9 (right), 0.8 (right), 0.6 (wrong), 0.5 (wrong).
        Answering everything gives 50%; from threshold 0.605 up only the
        two right answers remain (100%).
        Expected for a 90% target: the smallest grid threshold above 0.6."""
        def p(conf, label):
            rest = (1 - conf) / 2
            d = {c: rest for c in fx.CLASSES}
            d[label] = conf
            return d
        true = ["person", "car", "other", "other"]
        posts = [p(0.9, "person"), p(0.8, "car"), p(0.6, "car"), p(0.5, "car")]
        t = fx.pick_threshold(true, posts, 0.90)
        self.assertGreater(t, 0.6)
        self.assertLessEqual(t, 0.8)
        self.assertEqual(min(g for g in fx.THRESHOLD_GRID if g > 0.6), t)


class TestPipeline(unittest.TestCase):

    def test_folds_split_by_image_and_cover_every_crop_once(self):
        """Expected: no image is in both train and test of any fold, and
        across the 5 folds every crop is tested exactly once."""
        rng = random.Random(1)
        rows = [{"image": f"img{rng.randrange(60)}.jpg", "label": "car", "id": i}
                for i in range(600)]
        tested = []
        for _, train, test in fx.fold_splits(rows):
            self.assertFalse({r["image"] for r in train} & {r["image"] for r in test})
            tested += [r["id"] for r in test]
        self.assertEqual(sorted(tested), list(range(600)))

    def test_log_features(self):
        """Expected: 'log_width' is the natural log of the width column."""
        row = {"width": "54", "red": "0.31"}
        self.assertAlmostEqual(fx.feature_value(row, "log_width"), math.log(54))
        self.assertAlmostEqual(fx.feature_value(row, "red"), 0.31)


if __name__ == "__main__":
    unittest.main()
