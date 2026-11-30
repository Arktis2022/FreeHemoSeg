"""R1 recipe regression tests; model weights and clinical data are unnecessary."""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

try:
    import torch
    import torchvision
except ImportError:
    torch = None

from model_training.r1_data import STAGES, R1Dataset, make_plan, sam_transform, sha256, validate_plan
from model_training.r1_inference import argmax_prompt_xy, binary_mask, prepare_image, sam_hflip_probability_mean2


@unittest.skipIf(torch is None, "Install torch/torchvision for R1 CPU tests")
class RecipeTests(unittest.TestCase):
    def test_schedule_budgets_and_separate_stages(self):
        for stage, expected in (("vm", 820), ("sam", 420)):
            plan = make_plan(40863, stage)
            validate_plan(plan, 40863, stage)
            self.assertEqual(plan, make_plan(40863, stage))
            updates = sum((len(e["indices"]) + 7) // 8 for e in plan["epochs"])
            self.assertEqual(updates * STAGES[stage]["updates_per_batch"], expected)
            self.assertTrue(all(len(set(e["indices"])) == len(e["indices"]) for e in plan["epochs"]))
        combined = {i for stage in ("vm", "sam") for e in make_plan(40863, stage)["epochs"] for i in e["indices"]}
        self.assertEqual(len(combined), 6065)
        plan["epochs"][0]["indices"][1] = plan["epochs"][0]["indices"][0]
        with self.assertRaises(ValueError):
            validate_plan(plan, 40863, "sam")

    def test_sam_transform_deterministic_and_preserves_rng(self):
        image = np.arange(512 * 512, dtype=np.uint8).reshape(512, 512)
        mask = np.zeros((512, 512), np.uint8)
        mask[200:280, 200:280] = 1
        random.seed(9)
        np.random.seed(9)
        torch.manual_seed(9)
        py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        a, b = sam_transform(image, mask, 199), sam_transform(image, mask, 199)
        self.assertEqual(random.getstate(), py_state)
        np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]))
        x, y = a["coords"][0].int().tolist()
        self.assertEqual(a["point_labels"].item(), int(a["mask"][0, y, x]))
        self.assertEqual(tuple(a["low_mask"].shape), (1, 128, 128))
        empty = sam_transform(image, np.zeros_like(mask), 199)
        self.assertEqual(empty["point_labels"].item(), 0)

    def test_independent_image_resampling_and_native_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            image = np.random.default_rng(4).integers(0, 256, (512, 512), dtype=np.uint8)
            mask = np.zeros((512, 512), np.uint8)
            mask[100:115, 105:124] = 1
            Image.fromarray(image).save(folder / "image.png")
            Image.fromarray(mask).save(folder / "mask.png")
            vm, sam = prepare_image(folder / "image.png")
            self.assertFalse(torch.equal(vm, sam))
            row = {"synthetic_image": str(folder / "image.png"), "normal_image": str(folder / "image.png"),
                   "lesion_mask": str(folder / "mask.png")}
            dataset = R1Dataset([row], "vm", {"indices": [0]})
            actual = dataset[0]["mask"][0].numpy()
            expected = np.array(Image.fromarray(mask).resize((256, 256), Image.Resampling.BICUBIC)) > 0
            np.testing.assert_array_equal(actual, expected)
            Image.fromarray(mask * 255).save(folder / "mask.png")
            with self.assertRaisesRegex(ValueError, "uint8 0/1"):
                dataset[0]

    def test_hflip_uses_mirrored_point_and_probability_mean(self):
        seen = []
        class Stub:
            def __call__(self, images, points):
                seen.append((images.clone(), points[0].clone()))
                # Different logits for the two calls distinguish probability
                # averaging from logit averaging.
                value = -2.0 if len(seen) == 1 else 1.0
                return {"masks": torch.full((1, 1, 2, 5), value)}
        images = torch.arange(10).reshape(1, 1, 2, 5).float()
        points = torch.tensor([[[1., 1.]]])
        probability = sam_hflip_probability_mean2(Stub(), images, points, torch.ones((1, 1), dtype=torch.int))
        self.assertEqual(seen[1][1].tolist(), [[[3., 1.]]])
        self.assertTrue(torch.equal(seen[1][0], images.flip(-1)))
        self.assertEqual(points.tolist(), [[[1., 1.]]])
        expected = (torch.sigmoid(torch.tensor(-2.)) + torch.sigmoid(torch.tensor(1.))) / 2
        self.assertTrue(torch.allclose(probability, torch.full_like(probability, expected)))
        self.assertFalse(torch.allclose(probability, torch.full_like(probability, torch.sigmoid(torch.tensor(-.5)))))
        np.testing.assert_array_equal(binary_mask(np.array([.3, .30001])), [False, True])
        maps = torch.tensor([[[0., 9., 0.], [0., 0., 9.]]])
        self.assertEqual(argmax_prompt_xy(maps).tolist(), [[[1., 0.]]])

    def test_inference_without_masks_saves_float32_probabilities(self):
        from model_training.samus import combo_test
        class VM(torch.nn.Module):
            def forward(self, x):
                fg = x[:, :1].clamp(0, 1)
                return torch.cat([1 - fg, fg], 1)
        class SAM(torch.nn.Module):
            def forward(self, x, points):
                return {"masks": x[:, :1] * 3 - 1}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            images = folder / "images"
            images.mkdir()
            Image.fromarray(np.full((512, 512), 123, np.uint8)).save(images / "slice.png")
            (folder / "vm.pt").write_bytes(b"mock VM checkpoint")
            (folder / "sam.pt").write_bytes(b"mock SAM checkpoint")
            args = SimpleNamespace(image_dir=str(images), output_dir=str(folder / "out"), manifest=None,
                                   device="cpu", vmunet_checkpoint=str(folder / "vm.pt"), samus_checkpoint=str(folder / "sam.pt"),
                                   mask_dir=None, samus_threshold=.3, vmunet_threshold=.3)
            with patch.object(combo_test, "build_model", side_effect=lambda stage, **kw: VM() if stage == "vm" else SAM()), \
                 patch.object(combo_test, "restore_model"):
                result = combo_test.run(args)
            data = np.load(folder / "out/sam_probabilities/slice.npy")
            self.assertEqual(data.dtype, np.float32)
            self.assertEqual(data.shape, (256, 256))
            self.assertFalse(np.all((data * 255) == np.round(data * 255)))
            self.assertEqual(len(result["records"]), 1)
            self.assertEqual(result["checkpoint_sha256"], {"vm": sha256(folder / "vm.pt"), "sam": sha256(folder / "sam.pt")})
            self.assertEqual(result["records"][0]["image_sha256"], sha256(images / "slice.png"))
            self.assertEqual(result["vmunet_threshold"], .3)

    def test_training_smoke_real_optimizer_updates_and_resume(self):
        from model_training import train_r1, r1_models
        class VM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(2))
            def forward(self, x):
                return torch.softmax(self.bias[None, :, None, None].expand(len(x), 2, 256, 256), 1)
        class SAM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(1))
            def forward(self, x, points):
                return {"low_res_logits": self.bias.expand(len(x), 1, 128, 128)}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            records = []
            mask = np.zeros((512, 512), np.uint8)
            mask[180:280, 180:280] = 1
            for i in range(8):
                Image.fromarray(np.full((512, 512), 120, np.uint8)).save(folder / f"normal{i}.png")
                Image.fromarray(mask).save(folder / f"mask{i}.png")
                records.append({"synthetic_image": f"normal{i}.png", "normal_image": f"normal{i}.png", "lesion_mask": f"mask{i}.png"})
            (folder / "train.json").write_text(json.dumps({"records": records}))
            (folder / "init.pt").write_bytes(b"stub initialization only")
            for stage, updates in (("vm", 2), ("sam", 1)):
                args = SimpleNamespace(stage=stage, manifest=str(folder / "train.json"), output_dir=str(folder / stage),
                                       pretrained=str(folder / "init.pt"), sampling_plan=None, smoke=True,
                                       prepare_only=False, resume=False, workers=0, device="cpu")
                with patch.object(r1_models, "build_model", side_effect=lambda stage, *a: VM() if stage == "vm" else SAM()):
                    result = train_r1.train(args)
                    self.assertEqual(result["steps"], updates)
                    self.assertEqual(result["examples"], 8)
                    args.resume = True
                    resumed = train_r1.train(args)
                    self.assertEqual(resumed["steps"], updates)


if __name__ == "__main__":
    unittest.main()
