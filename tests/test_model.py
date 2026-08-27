import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from kyrgyz_anpr.charset import VOCAB, decode
from kyrgyz_anpr.model import OCRModel, VisionBackbone
from kyrgyz_anpr.train import evaluate_predictions, train_one_epoch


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

    assert logits.shape == (2, 9, 10)


def test_ocr_model_uses_vocab_size_by_default():
    model = OCRModel(model_name="resnet18", pretrained=False)
    assert model.num_classes == len(VOCAB) + 1


def test_training_smoke_loop_runs_on_synthetic_data(tmp_path):
    data_root = tmp_path
    train_dir = data_root / "train"
    train_dir.mkdir()

    for idx in range(2):
        image = Image.new("RGB", (64, 288), color=(20 * idx, 30 * idx, 40 * idx))
        image.save(train_dir / f"img_{idx}.png")

    csv_path = data_root / "train.csv"
    csv_path.write_text(
        "path,label\n"
        "img_0.png,AB12\n"
        "img_1.png,CD34\n",
        encoding="utf-8",
    )

    dataset = OCRDatasetForTest(data_root)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        collate_fn=lambda batch: (
            torch.stack([item[0] for item in batch]),
            [item[1] for item in batch],
        ),
    )
    model = OCRModel(model_name="resnet18", pretrained=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    loss = train_one_epoch(model, loader, optimizer)
    assert torch.isfinite(torch.tensor(loss))


def test_ctc_decode_removes_repeated_characters_and_blanks():
    assert decode([0, 11, 11, 12, 0, 12, 0, 13]) == "ABC"
    assert decode([0, 0, 0]) == ""
    assert decode([11, 0, 12, 13]) == "ABC"


def test_evaluation_metrics_are_reported():
    metrics = evaluate_predictions(["AB12", "CD34"], ["AB12", "CD99"])
    assert metrics["exact_accuracy"] == 0.5
    assert metrics["character_accuracy"] > 0
    assert metrics["character_error_rate"] >= 0


class OCRDatasetForTest(torch.utils.data.Dataset):
    def __init__(self, data_root):
        self.data_root = data_root
        self.items = [
            ("img_0.png", [1, 2, 3, 4]),
            ("img_1.png", [5, 6, 7, 8]),
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        image = Image.open(self.data_root / "train" / path).convert("RGB")
        tensor = torch.tensor(list(image.getdata()), dtype=torch.float32).reshape(288, 64, 3).permute(2, 0, 1)
        return tensor, label

