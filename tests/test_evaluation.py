import unittest
import numpy as np

from evaluation.evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def test_slice_weighting_differs_from_case_weighting(self):
        g = np.array([[1, 0]], dtype=np.uint8)
        rows = [("a", "1", np.array([[.9, .1]], dtype=np.float32), g)]
        rows += [("b", str(i), np.array([[.1, .9]], dtype=np.float32), g) for i in range(3)]
        result = evaluate(rows, bootstrap=100)
        self.assertEqual(result["slice_macro_dice"], .25)
        self.assertEqual(result["case_macro_pixel_ap"], .75)
        self.assertEqual(result, evaluate(rows, bootstrap=100))

    def test_strict_threshold_and_ties(self):
        rows = [("a", "1", np.array([[.3, .3]], dtype=np.float64), np.array([[1, 0]]))]
        self.assertEqual(evaluate(rows)["slice_macro_dice"], 0)
        self.assertAlmostEqual(evaluate(rows, comparison=">=")["slice_macro_dice"], 2 / 3)
        self.assertEqual(evaluate(rows)["case_macro_pixel_ap"], .5)

    def test_empty_references_are_counted_and_excluded(self):
        rows = [("a", "1", np.ones((1, 2), dtype=float), np.array([[255, 0]])),
                ("b", "1", np.ones((1, 2), dtype=float), np.zeros((1, 2)))]
        result = evaluate(rows)
        self.assertEqual(result["n_excluded_lesion_negative_slices"], 1)
        self.assertEqual(result["n_retained_cases"], 1)
        self.assertIsNone(result["slice_macro_dice_95ci"])

    def test_rejects_invalid_inputs(self):
        valid = ("a", "1", np.ones((1, 2), dtype=float), np.array([[1, 0]]))
        with self.assertRaises(ValueError):
            evaluate([valid, valid])
        for p in [np.array([[255, 0]], dtype=np.uint8), np.array([[np.nan, .2]])]:
            with self.assertRaises(ValueError):
                evaluate([("a", "1", p, valid[-1])])


if __name__ == "__main__":
    unittest.main()
