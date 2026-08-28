import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, resize

from .charset import BLANK, TOKENS, decode
from .model import OCRModel
from .train import DEVICE


def preprocess_image(image, target_size=(64, 288)):
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL.Image.Image")
    image = image.convert("RGB")
    image = resize(image, target_size)
    return pil_to_tensor(image).float().div(255).unsqueeze(0)


def _decode_with_confidence(logits):
    probabilities = torch.softmax(logits, dim=-1)
    best_indices = probabilities.argmax(dim=-1).tolist()
    characters = []
    confidences = []
    previous = None
    for index, probability in zip(best_indices, probabilities):
        if index != BLANK and index != previous and index <= len(TOKENS):
            characters.append(TOKENS[index - 1])
            confidences.append(float(probability[index]))
        previous = index
    text = decode(best_indices)
    overall = sum(confidences) / len(confidences) if confidences else 0.0
    return text, confidences, overall


def _model_from_checkpoint(checkpoint):
    metadata = checkpoint.get("metadata", {})
    model_config = metadata.get("model", {})
    return OCRModel(
        model_name=model_config.get("model_name") or "resnet18",
        pretrained=False,
        img_size=tuple(model_config.get("img_size", (64, 288))),
        hidden_size=model_config.get("hidden_size") or 64,
        num_classes=model_config.get("num_classes") or len(TOKENS) + 1,
    )


def load_inference_model(checkpoint_path, device=None):
    device = device or DEVICE
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = _model_from_checkpoint(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint.get("metadata", {})


@torch.no_grad()
def predict_images(model, images, target_size=(64, 288), device=None):
    if device is None:
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else DEVICE
    batch = torch.cat([preprocess_image(image, target_size) for image in images]).to(device)
    outputs = model(batch)
    return [_prediction_from_logits(logits) for logits in outputs]


def _prediction_from_logits(logits):
    text, confidences, overall = _decode_with_confidence(logits)
    return {
        "text": text,
        "character_confidences": confidences,
        "overall_confidence": overall,
    }


def predict_paths(model, paths, target_size=(64, 288), device=None, metadata=None):
    results = []
    for path in paths:
        image = Image.open(path)
        prediction = predict_images(model, [image], target_size, device)[0]
        prediction["path"] = str(path)
        prediction["model_metadata"] = metadata or {}
        results.append(prediction)
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Run Kyrgyz ANPR inference.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", nargs="+")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.image:
        raise ValueError("At least one --image path is required.")
    model, metadata = load_inference_model(args.checkpoint)
    results = predict_paths(model, [Path(path) for path in args.image], metadata=metadata)
    output = json.dumps(results, indent=2)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
