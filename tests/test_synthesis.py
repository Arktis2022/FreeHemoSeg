"""Synthesis regression checks using artificial images, never patient data."""

import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

from anomaly_synthesis import derive_stream_seeds, synthesize_pseudo_hemorrhage
from anomaly_synthesis.random_shape import generate_shape_within_roi
from anomaly_synthesis.roi_selection import generate_candidate_roi


def artificial_inputs():
    """A deterministic native-sized phantom with multiple tissue components."""
    y, x = np.indices((512, 512))
    image = ((3 * x + 5 * y + (x * y) % 31) % 256).astype(np.uint8)
    seg = np.zeros_like(image)
    brain = ((x - 256) / 220) ** 2 + ((y - 256) / 200) ** 2 <= 1
    seg[brain] = 10
    seg[((x - 215) / 42) ** 2 + ((y - 250) / 90) ** 2 <= 1] = 20
    seg[((x - 292) / 48) ** 2 + ((y - 265) / 85) ** 2 <= 1] = 60
    seg[15:25, 15:25] = 60  # A small disconnected component to discard.
    key = np.where((seg == 20) | (seg == 60), seg, 0).astype(np.uint8)
    return image, seg, key, brain.astype(np.uint8)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


class SynthesisTests(unittest.TestCase):
    def test_frozen_g02_pixels_all_four_branches(self):
        # Golden values come from the separately archived frozen E04 generator,
        # not a second implementation of these functions. See fixture metadata.
        fixture = json.loads((Path(__file__).parent / "synthesis_golden.json").read_text())
        image, seg, key, _ = artificial_inputs()
        for row in fixture["cases"]:
            with self.subTest(scenario=row["scenario"]):
                result = synthesize_pseudo_hemorrhage(image, seg, key, seeds=row["seeds"])
                self.assertEqual(result["scenario"], row["scenario"])
                self.assertEqual(digest(result["image"]), row["image_sha256"])
                self.assertEqual(digest(result["lesion_mask"]), row["mask_sha256"])
                self.assertEqual(digest((result["roi_mask"] > 0).astype(np.uint8)), row["roi_sha256"])
                self.assertEqual(result["metadata"]["shape_attempts"], row["attempts"])

    def test_seed_repeats_without_using_or_changing_global_rng(self):
        image, seg, key, _ = artificial_inputs()
        random.seed(481)
        np.random.seed(852)
        python_before, numpy_before = random.getstate(), np.random.get_state()
        first = synthesize_pseudo_hemorrhage(image, seg, key, seed=47)
        self.assertEqual(random.getstate(), python_before)
        numpy_after = np.random.get_state()
        self.assertEqual(numpy_before[0], numpy_after[0])
        np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
        self.assertEqual(numpy_before[2:], numpy_after[2:])
        random.seed(123)
        np.random.seed(456)
        second = synthesize_pseudo_hemorrhage(image, seg, key, seed=47)
        for name in ("image", "lesion_mask", "roi_mask"):
            np.testing.assert_array_equal(first[name], second[name])
        self.assertEqual(first["metadata"], second["metadata"])

    def test_roi_redilation_reenters_excluded_label(self):
        _, seg, key, _ = artificial_inputs()
        for scenario, excluded in ((1, 20), (2, 60)):
            roi, _ = generate_candidate_roi(seg, key, scenario=scenario)
            self.assertTrue(np.any((roi > 0) & (key == excluded)))
            self.assertFalse(np.any(roi[15:25, 15:25]))
        wm, _ = generate_candidate_roi(seg, key, scenario=4)
        self.assertFalse(np.any((wm > 0) & (seg != 10)))

    def test_empty_roi_keeps_empty_mask_and_blurs_whole_slice(self):
        image, _, _, _ = artificial_inputs()
        empty = np.zeros_like(image)
        result = synthesize_pseudo_hemorrhage(image, empty, empty, seed=9)
        self.assertEqual(int(result["lesion_mask"].sum()), 0)
        self.assertEqual(result["metadata"]["shape_attempts"], 15)
        expected = cv2.GaussianBlur(image.astype(np.float64), (7, 7), 30).astype(np.uint8)
        np.testing.assert_array_equal(result["image"], expected)

    def test_shape_retries_advance_one_rng(self):
        # Empty ROI forces all retries, so the next draw exposes incorrect reseeding.
        roi = np.zeros((40, 40), dtype=np.uint8)
        actual, expected = np.random.default_rng(23), np.random.default_rng(23)
        mask, attempts = generate_shape_within_roi(roi.shape, roi, rng=actual, return_attempts=True)
        for _ in range(15):
            expected.integers(0, 256, size=roi.shape, dtype=np.uint8)
        self.assertEqual(attempts, 15)
        self.assertFalse(np.any(mask))
        np.testing.assert_array_equal(actual.integers(0, 256, 100), expected.integers(0, 256, 100))

    def test_historical_variants_are_explicit_and_paired(self):
        image, seg, key, _ = artificial_inputs()
        seeds = derive_stream_seeds(123, "phantom", "slice.png")
        baseline = synthesize_pseudo_hemorrhage(image, seg, key, seeds=seeds, recipe="historical-b0")
        shallow = synthesize_pseudo_hemorrhage(image, seg, key, seeds=seeds, recipe="historical-aplus")
        np.testing.assert_array_equal(baseline["lesion_mask"], shallow["lesion_mask"])
        self.assertTrue(np.all(shallow["image"] >= baseline["image"]))
        self.assertTrue(np.any(shallow["image"] > baseline["image"]))
        with self.assertRaises(ValueError):
            synthesize_pseudo_hemorrhage(image, seg, key, seed=1, seeds=seeds)
        with self.assertRaises(ValueError):
            generate_candidate_roi(seg, key, scenario=5)

    def test_cli_repeated_png_bytes_and_seed_replay(self):
        image, seg, key, _ = artificial_inputs()
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            for label, array in (("image", image), ("tissue", seg), ("key", key)):
                Image.fromarray(array).save(directory / f"{label}.png")
            common = ["--img", str(directory / "image.png"), "--seg", str(directory / "tissue.png"),
                      "--key-seg", str(directory / "key.png")]
            for run in ("first", "second"):
                subprocess.run([sys.executable, "-m", "anomaly_synthesis.run_example", *common,
                                "--out-dir", str(directory / run), "--seed", "17"],
                               cwd=root, check=True, capture_output=True, text=True)
            metadata = json.loads((directory / "first/image_synthesis.json").read_text())
            with Image.open(directory / "first/image_lesion_mask.png") as mask:
                self.assertEqual(mask.mode, "L")
                self.assertEqual(set(np.unique(mask).tolist()), {0, 1})
            (directory / "seeds.json").write_text(json.dumps(metadata["stream_seeds"]))
            subprocess.run([sys.executable, str(root / "anomaly_synthesis/run_example.py"), *common,
                            "--out-dir", str(directory / "replay"),
                            "--stream-seeds", str(directory / "seeds.json")],
                           cwd=root, check=True, capture_output=True, text=True)
            for path in (directory / "first").iterdir():
                for run in ("second", "replay"):
                    self.assertEqual(path.read_bytes(), (directory / run / path.name).read_bytes())


if __name__ == "__main__":
    unittest.main()
