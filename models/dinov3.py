from pathlib import Path

import timm
from timm.data import create_transform, resolve_model_data_config


def load_dinov3():
    cache = Path(__file__).resolve().parents[1] / "checkpoints" / "dinov3"
    model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True,
                              cache_dir=str(cache), img_size=224, num_classes=0, global_pool="token")
    return model.requires_grad_(False).eval()


def recognition(device):
    model = load_dinov3().to(device)
    return model, create_transform(**resolve_model_data_config(model), is_training=False)


def patch_grid(model, x):
    patches = model.forward_features(x)[:, model.num_prefix_tokens:]
    return patches.transpose(1, 2).reshape(len(x), 384, 14, 14)
