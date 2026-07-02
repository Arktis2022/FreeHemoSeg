"""Build a Samus (vit_b/vit_l/vit_h) model and load a compatible checkpoint.

Follows SAM's own builder pattern (build_sam.py), instantiating the
CBA-adapted ImageEncoderViT (models/.../image_encoder.py) together with the
unmodified PromptEncoder/MaskDecoder/TwoWayTransformer.
"""

from functools import partial

import torch
from torch.nn import functional as F

from .modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Samus, TwoWayTransformer


def build_samus_vit_b(args, checkpoint=None):
    return _build_samus(args, encoder_embed_dim=768, encoder_depth=12,
                         encoder_num_heads=12, encoder_global_attn_indexes=[2, 5, 8, 11],
                         checkpoint=checkpoint)


def build_samus_vit_l(args, checkpoint=None):
    return _build_samus(args, encoder_embed_dim=1024, encoder_depth=24,
                         encoder_num_heads=16, encoder_global_attn_indexes=[5, 11, 17, 23],
                         checkpoint=checkpoint)


def build_samus_vit_h(args, checkpoint=None):
    return _build_samus(args, encoder_embed_dim=1280, encoder_depth=32,
                         encoder_num_heads=16, encoder_global_attn_indexes=[7, 15, 23, 31],
                         checkpoint=checkpoint)


samus_model_registry = {
    "default": build_samus_vit_h,
    "vit_h": build_samus_vit_h,
    "vit_l": build_samus_vit_l,
    "vit_b": build_samus_vit_b,
}


def _build_samus(args, encoder_embed_dim, encoder_depth, encoder_num_heads,
                  encoder_global_attn_indexes, checkpoint=None):
    prompt_embed_dim = 256
    image_size = args.encoder_input_size
    patch_size = image_size // 32
    image_embedding_size = image_size // patch_size

    samus = Samus(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=2, embedding_dim=prompt_embed_dim,
                                           mlp_dim=2048, num_heads=8),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
    )
    samus.eval()

    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            state_dict = torch.load(f, map_location="cpu")
        try:
            samus.load_state_dict(state_dict)
        except RuntimeError:
            # Checkpoint is a vanilla-SAM checkpoint (or a different input
            # resolution): keep only overlapping keys, and interpolate the
            # relative-position embeddings of the four global-attention
            # blocks to the new token grid size.
            samus_dict = samus.state_dict()
            dict_trained = {k: v for k, v in state_dict.items() if k in samus_dict}
            token_size = image_size // patch_size
            rel_pos_keys = [k for k in dict_trained if "rel_pos" in k]
            global_rel_pos_keys = [k for k in rel_pos_keys
                                    if any(str(i) in k for i in (2, 5, 8, 11))]
            for k in global_rel_pos_keys:
                params = dict_trained[k].unsqueeze(0).unsqueeze(0)
                _, w = dict_trained[k].shape
                params = F.interpolate(params, (token_size * 2 - 1, w),
                                        mode="bilinear", align_corners=False)
                dict_trained[k] = params[0, 0]
            samus_dict.update(dict_trained)
            samus.load_state_dict(samus_dict)

    return samus
