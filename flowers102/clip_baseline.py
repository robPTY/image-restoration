import open_clip
import torch
from torchvision.datasets import Flowers102

from resnet_baseline import ROOT, embeddings, fewshot, save_scores


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    architecture = "ViT-B-32-quickgelu"
    model, _, transform = open_clip.create_model_and_transforms(
        architecture, pretrained="openai", device=device, cache_dir=str(ROOT / "checkpoints" / "clip")
    )
    model.eval()
    prompts = [f"a photo of a {name}, a type of flower." for name in Flowers102.classes]
    tokens = open_clip.get_tokenizer(architecture)(prompts).to(device)
    text = model.encode_text(tokens, normalize=True).cpu()
    test, targets = embeddings(model.encode_image, "test", device, transform)
    acc = ((test @ text.T).argmax(1) == targets).float().mean().item()
    print(f"Zero-shot: {100 * acc:.2f}%", flush=True)
    train, labels = embeddings(model.encode_image, "train", device, transform)
    save_scores([("", 0, acc)] + fewshot(train, labels, test, targets), "clip_scores.csv")


if __name__ == "__main__":
    main()
