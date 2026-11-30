"""Model construction and trusted local checkpoint loading for R1."""
from types import SimpleNamespace


def build_model(stage, pretrained=None, device="cuda:0"):
    if stage == "vm":
        from .vmunet.models.vmunet.vmunet import VMUNet
        model = VMUNet(input_channels=3, num_classes=2, depths=(2, 2, 2, 2),
                       depths_decoder=(2, 2, 2, 1), drop_path_rate=.2,
                       load_ckpt_path=str(pretrained) if pretrained is not None else None)
        if pretrained is not None:
            model.load_from()
    elif stage == "sam":
        from .samus.models.segment_anything_samus.build_sam_us import samus_model_registry
        model = samus_model_registry["vit_b"](args=SimpleNamespace(encoder_input_size=256),
                                             checkpoint=str(pretrained) if pretrained is not None else None)
    else:
        raise ValueError("stage must be vm or sam")
    return model.to(device)


def load_checkpoint(path):
    """Only load checkpoints obtained from a trusted source (PyTorch pickle)."""
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch 1.13
        return torch.load(path, map_location="cpu")


def restore_model(model, path):
    checkpoint = load_checkpoint(path)
    state = checkpoint.get("model_state_dict", checkpoint)
    state = {k: v for k, v in state.items()
             if not (k.endswith("total_ops") or k.endswith("total_params"))}
    model.load_state_dict(state, strict=True)
    return checkpoint.get("metadata", {})
