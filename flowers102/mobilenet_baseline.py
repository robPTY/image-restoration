import timm
import torch
from timm.data import create_transform, resolve_model_data_config

from resnet_baseline import ROOT, embeddings, fewshot, save_scores


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(
        "mobilenetv3_small_050.lamb_in1k", pretrained=True,
        cache_dir=str(ROOT / "checkpoints" / "mobilenet"),
    )
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    encoder = torch.nn.Sequential(
        model.conv_stem, model.bn1, model.blocks,
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1),
    ).eval().to(device)
    del model
    print(f"Encoder parameters: {sum(p.numel() for p in encoder.parameters()):,}", flush=True)
    train, labels = embeddings(encoder, "train", device, transform)
    test, targets = embeddings(encoder, "test", device, transform)
    save_scores(fewshot(train, labels, test, targets), "mobilenet_scores.csv")


if __name__ == "__main__":
    main()
