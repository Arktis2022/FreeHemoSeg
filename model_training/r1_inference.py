"""R1 single-pass VM inference and SAM horizontal-flip probability averaging."""
import numpy as np
from PIL import Image


def prepare_image(path):
    """Independent resampling from the original grayscale image for each model."""
    import torch
    with Image.open(path) as source:
        source = source.convert("L")
        vm = np.array(source.resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32) / 255.
        sam = np.array(source.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.
    return (torch.from_numpy(vm)[None].repeat(3, 1, 1),
            torch.from_numpy(sam)[None].repeat(3, 1, 1))


def argmax_prompt_xy(maps):
    """Return one (x,y) point per BxHxW probability map; first maximum wins."""
    import torch
    if maps.ndim != 3 or not torch.isfinite(maps).all():
        raise ValueError("Expected finite BxHxW probability maps")
    width = maps.shape[-1]
    flat = maps.flatten(1).argmax(1)
    return torch.stack((flat % width, flat // width), dim=1).float()[:, None, :]


def sam_hflip_probability_mean2(model, images, coords, labels):
    import torch
    mirrored = coords.clone()
    mirrored[..., 0] = images.shape[-1] - 1 - mirrored[..., 0]
    original = torch.sigmoid(model(images, (coords, labels))["masks"])
    reflected = torch.sigmoid(model(torch.flip(images, [-1]), (mirrored, labels))["masks"])
    return (original + torch.flip(reflected, [-1])) * .5


def predict(vm, sam, vm_images, sam_images):
    """Return unthresholded float probabilities; no ground-truth prompts/gating."""
    import torch
    with torch.inference_mode():
        coarse = vm(vm_images)[:, 1]
        coords = argmax_prompt_xy(coarse)
        labels = torch.ones(coords.shape[:2], dtype=torch.int, device=coords.device)
        refined = sam_hflip_probability_mean2(sam, sam_images, coords, labels)[:, 0]
    if coarse.shape != refined.shape or not torch.isfinite(refined).all():
        raise ValueError("Invalid SAM output grid or values")
    return coarse, refined, coords


def binary_mask(probabilities, threshold=.3):
    # The frozen automatic display/stress threshold is strict >0.3.
    return np.asarray(probabilities) > threshold
