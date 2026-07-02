"""Samus: SAM adapted for medical image segmentation with a point prompt.

Reuses SAM's original PromptEncoder and MaskDecoder unmodified, and adapts
only the ImageEncoderViT (see models/segment_anything_samus/modeling/image_encoder.py
for the CNN-branch + cross-branch-attention additions, eAppendix 7). At
construction time, all PromptEncoder/MaskDecoder parameters are frozen, and
within the image encoder only the newly added components (cnn_embed,
post_pos_embed, Adapter/AugAdapter modules, and the relative-position
embeddings of the four global-attention blocks) remain trainable — the
original ViT backbone weights inherited from SAM are frozen.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .image_encoder import ImageEncoderViT
from .mask_decoder import MaskDecoder
from .prompt_encoder import PromptEncoder


class Samus(nn.Module):
    mask_threshold: float = 0.0

    def __init__(self, image_encoder: ImageEncoderViT, prompt_encoder: PromptEncoder,
                 mask_decoder: MaskDecoder, pixel_mean=(123.675, 116.28, 103.53),
                 pixel_std=(58.395, 57.12, 57.375)):
        super().__init__()
        self.image_encoder = image_encoder
        self.prompt_encoder = prompt_encoder
        self.mask_decoder = mask_decoder
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)

        for param in self.prompt_encoder.parameters():
            param.requires_grad = False
        for param in self.mask_decoder.parameters():
            param.requires_grad = False

        trainable_markers = ("cnn_embed", "post_pos_embed", "Adapter",
                              "2.attn.rel_pos", "5.attn.rel_pos",
                              "8.attn.rel_pos", "11.attn.rel_pos")
        for name, param in self.image_encoder.named_parameters():
            if not any(marker in name for marker in trainable_markers):
                param.requires_grad = False

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, imgs, pt, bbox=None):
        """Args:
            imgs: (B, C, H, W) input images.
            pt: (coords, labels) point prompt, coords (B, N, 2), labels (B, N).
            bbox: unused by the point-prompt training recipe; kept for
                interface compatibility with box-prompted variants.

        Returns:
            dict with 'low_res_logits' (B, 1, low_res, low_res) and
            'masks' (B, 1, H, W), the upsampled logits.
        """
        image_embedding = self.image_encoder(imgs)
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=pt, boxes=None, masks=None,
        )
        low_res_logits, _ = self.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        masks = F.interpolate(low_res_logits, imgs.shape[-2:], mode="bilinear", align_corners=False)
        return {"low_res_logits": low_res_logits, "masks": masks}

    def postprocess_masks(self, masks, input_size, original_size):
        masks = F.interpolate(masks, (self.image_encoder.img_size,) * 2,
                               mode="bilinear", align_corners=False)
        masks = masks[..., :input_size[0], :input_size[1]]
        return F.interpolate(masks, original_size, mode="bilinear", align_corners=False)

    def preprocess(self, x):
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        pad_h, pad_w = self.image_encoder.img_size - h, self.image_encoder.img_size - w
        return F.pad(x, (0, pad_w, 0, pad_h))
