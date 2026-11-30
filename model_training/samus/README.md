# SAMUS refinement

Use the [R1 training and inference instructions](../README.md) in the parent
directory. The R1 SAMUS recipe uses Adam lr 0.0005, 165 sampled sources per
epoch, 20 epochs, 420 updates, transformed synthetic point prompts and a fixed
final checkpoint. Its prompt encoder and mask decoder remain frozen.

`combo_test.py` is the current image-only R1 inference entry point. It runs VM
once, uses its peak as the point prompt and averages the original and mirrored
SAM probabilities. Mirrored prompt x is `W−1−x`; the fixed mask threshold is
strictly `>0.3`. It accepts both plain state dictionaries and R1 training
checkpoints and saves float32 probability maps. Reference masks are optional
and never supply prompts.

`train.py`, `config.py`, `dataset.py` and standalone `test.py` are legacy
examples. The standalone test uses reference-derived point prompts, so it does
not evaluate automatic FreeHemoSeg inference. Percentage subsampling, simplified
legacy transforms and best-validation checkpoint selection differ from R1.
The R1 entry point is `python -m model_training.train_r1`, not these scripts.
