import argparse
import csv
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .dataset import classify_plate_type
from .inference import load_inference_model, predict_images

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def find_images(image_dir):
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Test directory not found: {image_dir}")
    return sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _csv_path(path, relative_to):
    path = Path(path)
    relative_to = Path(relative_to)
    if path.is_absolute() != relative_to.is_absolute():
        path = path.resolve()
        relative_to = relative_to.resolve()
    path = path.relative_to(relative_to)
    return path.as_posix()


def _format_label(label):
    label = label.strip().upper()
    if label.startswith("KG"):
        return f"<KG>{label[2:]}"
    if len(label) >= 2 and label[:2].isdigit() and label[2:].startswith("KG"):
        return f"{label[:2]}<KG>{label[4:]}"
    return label


def _select_model_for_image(model_bundle, image):
    if not isinstance(model_bundle, dict):
        return model_bundle

    width, height = image.size
    ratio = width / height if height else 0.0
    plate_type = classify_plate_type(ratio, target_ratio=1.8, tolerance=0.15)
    return model_bundle.get(plate_type, next(iter(model_bundle.values())))


def _load_checkpoint_bundle(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_dir():
        model, _ = load_inference_model(str(checkpoint_path))
        return {"default": model}

    bundle = {}
    for plate_type in ("double_line", "single_line"):
        model_path = checkpoint_path / plate_type / "best.pt"
        if model_path.exists():
            model, _ = load_inference_model(str(model_path))
            bundle[plate_type] = model

    if not bundle:
        raise FileNotFoundError(
            f"No checkpoint models were found under {checkpoint_path}. "
            "Expected a directory with double_line/best.pt and/or single_line/best.pt files."
        )

    return bundle


def write_predictions_csv(model_or_bundle, image_dir, output_path, batch_size=32):
    image_dir = Path(image_dir)
    image_paths = find_images(image_dir)
    relative_to = image_dir.parent
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["path", "label"])

        if isinstance(model_or_bundle, dict):
            for path in tqdm(
                image_paths,
                desc="Processing images",
                unit="image",
                dynamic_ncols=True,
            ):
                with Image.open(path) as image:
                    model = _select_model_for_image(model_or_bundle, image)
                    target_size = getattr(model, "img_size", (64, 288))
                    prediction = predict_images(model, [image], target_size=target_size)[0]
                writer.writerow([
                    _csv_path(path, relative_to),
                    _format_label(prediction["text"]),
                ])
            return output_path

        model = model_or_bundle
        target_size = getattr(model, "img_size", (64, 288))
        for start in tqdm(
            range(0, len(image_paths), batch_size),
            desc="Processing batches",
            unit="batch",
            dynamic_ncols=True,
        ):
            batch_paths = image_paths[start : start + batch_size]
            with_image_files = [Image.open(path) for path in batch_paths]
            try:
                predictions = predict_images(model, with_image_files, target_size=target_size)
            finally:
                for image in with_image_files:
                    image.close()
            writer.writerows(
                [_csv_path(path, relative_to), _format_label(prediction["text"])]
                for path, prediction in zip(batch_paths, predictions)
            )

    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run ANPR inference on a directory of test images."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint file or experiment directory containing plate-type subfolders.",
    )
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    model_bundle = _load_checkpoint_bundle(args.checkpoint)
    output_path = write_predictions_csv(
        model_bundle,
        args.test_dir,
        args.output,
        batch_size=args.batch_size,
    )
    print(f"Wrote predictions to {output_path}")


if __name__ == "__main__":
    main()
