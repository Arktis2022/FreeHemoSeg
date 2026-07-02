"""VM-Unet: a VMamba-based U-Net for coarse GMH-IVH localization (FreeHemoSeg, eAppendix 6).

Thin wrapper around the VSSM backbone (models/vmunet/vmamba.py, adapted from the
official VM-UNet / VMamba implementation) that adds:
  - automatic 1->3 channel repetition (the backbone's encoder is initialized from
    an ImageNet-style RGB-pretrained checkpoint),
  - a softmax on the output logits (the model output is a 2-channel
    background/hemorrhage probability map, not raw logits),
  - loading of the `vmamba_small_e238_ema` pretrained checkpoint into both the
    encoder (`layers.*`) and, via a reversed-order key mapping, the decoder
    (`layers_up.*`), since VMamba itself has no decoder to source weights from.
"""

import torch
from torch import nn

from models.vmunet.vmamba import VSSM


class VMUNet(nn.Module):
    def __init__(self, input_channels=3, num_classes=2, depths=(2, 2, 2, 2),
                 depths_decoder=(2, 2, 2, 1), drop_path_rate=0.2, load_ckpt_path=None):
        super().__init__()
        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes
        self.vmunet = VSSM(
            in_chans=input_channels,
            num_classes=num_classes,
            depths=list(depths),
            depths_decoder=list(depths_decoder),
            drop_path_rate=drop_path_rate,
        )

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        logits = self.vmunet(x)
        return torch.softmax(logits, dim=1)

    def load_from(self):
        """Load the VMamba encoder checkpoint into both encoder and decoder.

        The pretrained checkpoint only contains encoder weights (`layers.N`).
        The decoder (`layers_up.N`) is a mirrored structure, so it is
        initialized from the same weights via the mapping
        layers.0 -> layers_up.3, layers.1 -> layers_up.2, ... (last encoder
        stage mirrors the first decoder stage, and so on).
        """
        if self.load_ckpt_path is None:
            return

        checkpoint = torch.load(self.load_ckpt_path, map_location="cpu")
        pretrained_dict = checkpoint["model"]
        model_dict = self.vmunet.state_dict()

        encoder_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(encoder_dict)
        self.vmunet.load_state_dict(model_dict)
        print(f"[VMUNet] encoder: loaded {len(encoder_dict)}/{len(pretrained_dict)} "
              f"pretrained tensors")

        mirror_map = {"layers.0": "layers_up.3", "layers.1": "layers_up.2",
                      "layers.2": "layers_up.1", "layers.3": "layers_up.0"}
        decoder_dict = {}
        for k, v in pretrained_dict.items():
            for src_prefix, dst_prefix in mirror_map.items():
                if src_prefix in k:
                    decoder_dict[k.replace(src_prefix, dst_prefix)] = v
                    break

        model_dict = self.vmunet.state_dict()
        decoder_dict = {k: v for k, v in decoder_dict.items() if k in model_dict}
        model_dict.update(decoder_dict)
        self.vmunet.load_state_dict(model_dict)
        print(f"[VMUNet] decoder: loaded {len(decoder_dict)} mirrored pretrained tensors")
