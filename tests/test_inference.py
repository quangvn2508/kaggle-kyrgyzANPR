import torch
from PIL import Image

from kyrgyz_anpr.inference import predict_images, preprocess_image
from kyrgyz_anpr.run import _format_label, write_predictions_csv


class FixedModel(torch.nn.Module):
    def forward(self, images):
        logits = torch.full((images.shape[0], 4, 37), -10.0)
        logits[:, 0, 1] = 10.0
        logits[:, 1, 2] = 10.0
        logits[:, 2, 0] = 10.0
        logits[:, 3, 0] = 10.0
        return logits


def test_preprocess_image_is_fixed_rgb_tensor():
    tensor = preprocess_image(Image.new("L", (20, 10)), target_size=(8, 16))
    assert tensor.shape == (1, 3, 8, 16)
    assert tensor.dtype == torch.float32


def test_predict_images_decodes_ctc_and_reports_confidence():
    results = predict_images(FixedModel(), [Image.new("RGB", (16, 8))])
    assert results[0]["text"] == "01"
    assert len(results[0]["character_confidences"]) == 2
    assert 0.0 < results[0]["overall_confidence"] <= 1.0


def test_format_label_replaces_only_first_kg():
    assert _format_label("01KG203KGABS") == "01<KG>203KGABS"
    assert _format_label("01A234") == "01A234"


def test_format_label_preserves_optional_region_prefix():
    assert _format_label("01KG203ABS") == "01<KG>203ABS"
    assert _format_label("KGB3470C") == "<KG>B3470C"


def test_write_predictions_csv_scans_images_and_writes_relative_paths(tmp_path):
    test_dir = tmp_path / "test"
    nested_dir = test_dir / "nested"
    nested_dir.mkdir(parents=True)
    Image.new("RGB", (16, 8)).save(test_dir / "image_0002.png")
    Image.new("RGB", (16, 8)).save(nested_dir / "image_0001.png")
    (test_dir / "notes.txt").write_text("ignored", encoding="utf-8")
    output_path = write_predictions_csv(
        FixedModel(), test_dir, tmp_path / "labels.csv"
    )

    assert output_path == tmp_path / "labels.csv"
    assert output_path.read_text(encoding="utf-8") == (
        "path,label\n"
        "test/image_0002.png,01\n"
        "test/nested/image_0001.png,01\n"
    )
