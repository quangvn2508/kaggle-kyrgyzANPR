import argparse

import torch
from torchvision.transforms.functional import to_tensor

from kyrgyz_anpr.dataset import ANPRDataset
from kyrgyz_anpr.model import OCRModel, VisionBackbone


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a single sample through the current backbone for inspection."
    )
    parser.add_argument(
        "data_root",
        help="Path to the dataset root containing train.csv and the train/ folder.",
    )
    parser.add_argument(
        "--model-name",
        default="resnet18",
        help="Backbone model to use from timm (default: resnet18).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    img_size = (64, 288)

    dataset = ANPRDataset(args.data_root, target_size=img_size, transform=None)
    if len(dataset) == 0:
        raise ValueError(f"No samples found in dataset root: {args.data_root}")

    sample = dataset[0]
    image = sample["image"]
    tensor = to_tensor(image).unsqueeze(0)

    # Inspect VisionBackbone
    print("=" * 60)
    print("VISION BACKBONE INSPECTION")
    print("=" * 60)
    backbone = VisionBackbone(model_name=args.model_name, pretrained=False)
    backbone.eval()

    with torch.no_grad():
        output = backbone(tensor)

    print("Dataset sample:")
    print(f"  filename: {sample['filename']}")
    print(f"  plate_number: {sample['plate_number']}")
    print(f"  image_size: {tuple(image.size)}")
    print("\nBackbone output:")
    print(f"  type: {type(output).__name__}")

    if isinstance(output, (list, tuple)):
        print(f"  item_count: {len(output)}")
        for idx, item in enumerate(output):
            print(f"  item[{idx}] shape: {tuple(item.shape)}")
            print(f"  item[{idx}] mean: {item.float().mean().item():.4f}")
            print(f"  item[{idx}] std: {item.float().std().item():.4f}")
    else:
        print(f"  shape: {tuple(output.shape)}")
        print(f"  mean: {output.float().mean().item():.4f}")
        print(f"  std: {output.float().std().item():.4f}")

    # Inspect OCRModel
    print("\n" + "=" * 60)
    print("OCR MODEL INSPECTION")
    print("=" * 60)
    ocr_model = OCRModel(
        model_name=args.model_name,
        pretrained=False,
        img_size=img_size,
        hidden_size=64,
        num_classes=37,
    )
    ocr_model.eval()

    with torch.no_grad():
        logits = ocr_model(tensor)

    print(f"\nOCR logits shape: {tuple(logits.shape)}")
    print(f"  (batch_size, seq_len, num_classes) = {logits.shape}")

    # Decode per-character predictions
    probs = torch.softmax(logits, dim=2)
    predicted_classes = torch.argmax(logits, dim=2)  # (batch, seq_len)
    confidences = torch.max(probs, dim=2).values  # (batch, seq_len)

    print("\nPer-character predictions for sample:")
    print(f"  predicted_sequence: {predicted_classes[0].tolist()}")
    print(f"  confidences: {[f'{c:.4f}' for c in confidences[0].tolist()]}")
    print(f"  mean_confidence: {confidences[0].mean().item():.4f}")

    # Show top character at each position
    print("\nTop-3 predictions per position:")
    for pos in range(min(logits.shape[1], 8)):  # Show first 8 positions
        top_classes = torch.topk(logits[0, pos], 3).indices.tolist()
        top_probs = torch.topk(probs[0, pos], 3).values.tolist()
        print(f"  pos[{pos}]: classes={top_classes}, "
              f"probs={[f'{p:.4f}' for p in top_probs]}")


if __name__ == "__main__":
    main()
