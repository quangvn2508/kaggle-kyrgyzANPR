import torch
from PIL import Image

from kyrgyz_anpr.inference import predict_images, preprocess_image


class FixedModel(torch.nn.Module):
    def forward(self, images):
        logits = torch.full((images.shape[0], 4, 37), -10.0)
        logits[:, 0, 1] = 10.0
        logits[:, 1, 1] = 10.0
        logits[:, 2, 0] = 10.0
        logits[:, 3, 2] = 10.0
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
