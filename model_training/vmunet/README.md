# VM-UNet coarse localization

For the R1 fixed-budget training and paired VM/SAM inference commands, use the
[parent README](../README.md). R1 uses 326 sampled sources per epoch, 10 epochs,
820 optimizer updates, and fixed-final checkpoint selection. Images and native
0/1 masks follow the explicitly recorded historical resize behavior.

`models/vmunet` and `losses.py` provide the VMamba-based network and focal loss.
`train.py`, `config.py`, `dataset.py` and `test.py` are legacy examples retained
for compatibility. Their percentage-based sampling does not reproduce R1.
