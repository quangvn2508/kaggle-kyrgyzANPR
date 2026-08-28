import argparse
import csv
from pathlib import Path

from PIL import Image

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


def write_predictions_csv(model, image_dir, output_path, batch_size=32):
    image_dir = Path(image_dir)
    image_paths = find_images(image_dir)
    relative_to = image_dir.parent
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_size = getattr(model, "img_size", (64, 288))

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["path", "label"])
        for start in range(0, len(image_paths), batch_size):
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
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    model, _ = load_inference_model(args.checkpoint)
    output_path = write_predictions_csv(
        model,
        args.test_dir,
        args.output,
        batch_size=args.batch_size,
    )
    print(f"Wrote predictions to {output_path}")


if __name__ == "__main__":
    main()
