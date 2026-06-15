import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from kyrgyz_anpr.model import OCRModel, VisionBackbone


def test_backbone_returns_feature_vector():
    model = VisionBackbone(model_name="resnet18", pretrained=False)

    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        features = model(x)

    assert features.shape[0] == 2
    assert features.ndim == 2


def test_backbone_rejects_invalid_model_name():
    try:
        VisionBackbone(model_name="not-a-real-model")
    except ValueError as exc:
        assert "Unsupported model_name" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid model name")


def test_vit_preprocessing_pads_non_divisible_input():
    model = VisionBackbone(model_name="vit_tiny_patch16_224", pretrained=False)
    image = Image.new("RGB", (16, 16), color=(10, 20, 30))

    x = to_tensor(image).unsqueeze(0)

    with torch.no_grad():
        features = model(x)

    assert features.shape[0] == 1

def test_ocr_model_outputs_class_logits():
    model = OCRModel(model_name="resnet18", pretrained=False, num_classes=10)

    x = torch.randn(2, 3, 68, 288)
    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (2, 27, 10)

