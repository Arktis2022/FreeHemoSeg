# Pseudo GMH-IVH anomaly synthesis

The default `g02` recipe reproduces the pixel-generation operations used for
the final revised FreeHemoSeg models. It takes a normal T2-weighted slice and
anatomical tissue maps; it does not use real lesion annotations.

## Recipes

| Recipe | White-matter branch probability q | Shape sigma | Intensity offset |
| --- | ---: | ---: | ---: |
| `g02` (default) | 0.05 | 15 | −0.1 |
| `historical-b0` | 0.10 | 15 | 0.0 |
| `historical-aplus` | 0.10 | 15 | +0.1 |

The historical options are the earlier paired B0/Aplus recipes, not the final
G02 training configuration. All three use the following operations:

1. Select one of four anatomical ROI branches with probabilities
   `[(1−q)/3, (1−q)/3, (1−q)/3, q]`. For the historical q=0.10 setting, the
   original Python weights `[0.3, 0.3, 0.3, 0.1]` are retained exactly.
2. Form the joint ventricle/DGM mask (labels 20/60), and dilate it three
   times with a 5×5 square kernel. Branch 1 excludes label 20 and then
   dilates once more; branch 2 excludes label 60 and then dilates once
   more; branch 3 keeps the joint dilated region. Branch 4 instead uses
   white matter (label 10). Keep the largest 8-connected component.
   The final dilation in branches 1/2 can enter the excluded tissue again:
   these are candidate spatial regions, not strict tissue-only masks or
   clinical hemorrhage grades. No extra brain-mask clipping is applied.
3. Generate uint8 uniform noise over 0–255, blur with sigma 15, stretch the
   blurred image to the full 0–255 range, threshold at >200, apply a 9×9
   elliptical opening followed by closing, and intersect with the ROI.
   Retry up to 15 times, retaining empty masks if no draw overlaps.
4. Choose a base retained-signal multiplier interval from `[0.3,0.4]`,
   `[0.4,0.5]`, `[0.5,0.6]` with probabilities `[0.5,0.25,0.25]`. Draw the
   pixel multipliers from that interval, **then add the recipe offset**.
   G02 therefore has effective intervals `[0.2,0.3]`, `[0.3,0.4]`,
   `[0.4,0.5]`. Sampling directly from shifted bounds can change floating
   point rounding and is not the frozen operation.
5. Darken the lesion pixels in float64 and Gaussian-blur the **whole
   composited slice**, using a 7×7 kernel and sigma 30. Clip to 0–255 and
   convert to uint8. There is no additional contour/alpha boundary blend.

The frozen training inputs were aligned native 512×512 grayscale slices.
The API accepts other 2D sizes for demos; this does not reproduce the native
training resolution. `seg` uses tissue labels multiplied by ten, and
`key_seg` contains the ventricle/DGM labels. The brain mask was used for
recording lesion-area statistics, not for an additional synthesis constraint.

## Run one slice

Install `numpy`, `opencv-python`, and `Pillow`. From the repository root:

```bash
python -m anomaly_synthesis.run_example \
    --img input/image.png \
    --seg input/tissue.png \
    --key-seg input/ventricle_dgm.png \
    --out-dir output \
    --recipe g02 --seed 0
```

The existing images in `example_data/` can also be used as inputs. Direct
script invocation (`python anomaly_synthesis/run_example.py ...`) is supported.
Use `--scenario 1`, `2`, `3`, or `4` to force a branch for inspection. The
command writes the synthesized image, a 0/1 lesion-mask PNG for training,
a separate visible 0/255 lesion preview, the candidate ROI, and JSON
containing the recipe and three replay seeds. Use `*_lesion_mask.png` in
the training manifest; `*_lesion_preview.png` is only for viewing. The
Python API also returns the lesion mask as 0/1.

```python
from anomaly_synthesis import derive_stream_seeds, synthesize_pseudo_hemorrhage

seeds = derive_stream_seeds(20261110, "example-source", "slice.png")
result = synthesize_pseudo_hemorrhage(image, tissue, key_tissue, seeds=seeds)
# result["image"], result["lesion_mask"], result["roi_mask"], result["metadata"]
```

## Reproducibility and training use

All randomness is local: Python `random.Random` selects the branch, and
separate NumPy generators control shape and intensity. `--seed` controls
all of them, including every shape retry. Calls do not alter global RNG
state. Source-specific seeds use SHA256 of
`pool_seed|source_id|source_name|stream`, taking the first eight bytes in
little-endian order. Use stable keys and keep the derived seeds when
building a dataset; do not change source indices or keys between runs.

For exact replay, pass the archived `branch`, `shape`, and `intensity` seed
mapping to `seeds=...`, or supply a JSON with those three fields via
`--stream-seeds`. Exact pixels also depend on using the same source arrays
and numerical-library versions. The unit tests use entirely synthetic
fixtures whose expected pixels were produced by the frozen generator.

The final training schedule used a fixed, pre-generated lesion for each
source. Materialize the source-specific images and masks once and reuse
them across epochs. Drawing fresh lesions each epoch or passing the same
single-image seed for every source changes that training protocol.

Run the synthesis checks from the repository root:

```bash
python -m unittest discover -s tests -p 'test_synthesis.py' -v
```
