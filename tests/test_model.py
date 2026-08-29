import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from kyrgyz_anpr.charset import TOKENS, VOCAB, decode, encode
from kyrgyz_anpr.config import ExperimentConfig, experiment_paths, load_experiment_config
from kyrgyz_anpr.dataset import classify_plate_type
from kyrgyz_anpr.model import OCRModel, VisionBackbone
from kyrgyz_anpr.train import (
    _balance_train_subset,
    apply_backbone_freeze_policy,
    build_run_metadata,
    evaluate,
    evaluate_predictions,
    save_checkpoint,
    train_one_epoch,
    train_plate_type_split,
)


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


def test_plate_type_classifier_distinguishes_double_and_single_line_plates():
    assert classify_plate_type(1.8) == "double_line"
    assert classify_plate_type(4.2) == "single_line"


def test_resnet50_backbone_is_available():
    model = VisionBackbone(model_name="resnet50", pretrained=False)
    model.eval()

    with torch.no_grad():
        features = model(torch.randn(1, 3, 32, 32))

    assert features.shape == (1, 2048)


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

    assert logits.shape == (2, 72, 10)


def test_ocr_model_uses_vocab_size_by_default():
    model = OCRModel(model_name="resnet18", pretrained=False)
    assert model.num_classes == len(TOKENS) + 1


def test_kg_is_encoded_and_decoded_as_one_token():
    encoded = encode("01<KG>203ABS")
    assert len(encoded) == 9
    assert decode(encoded) == "01<KG>203ABS"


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


def test_backbone_freeze_policy_freezes_only_the_pretrained_backbone():
    model = OCRModel(model_name="resnet18", pretrained=False)

    apply_backbone_freeze_policy(model, current_epoch=0, freeze_epochs=2)
    assert not any(param.requires_grad for param in model.backbone.parameters())
    assert any(param.requires_grad for param in model.bilstm.parameters())
    assert any(param.requires_grad for param in model.linear.parameters())

    apply_backbone_freeze_policy(model, current_epoch=2, freeze_epochs=2)
    assert all(param.requires_grad for param in model.backbone.parameters())


def test_ctc_decode_follows_standard_ctc_rules_for_repeated_characters():
    assert decode([0, 11, 11, 12, 0, 12, 0, 13]) == "ABBC"
    assert decode([0, 0, 0]) == ""
    assert decode([11, 0, 12, 13]) == "ABC"
    assert decode([11, 0, 11]) == "AA"
    assert decode([11, 11, 0, 11, 11]) == "AA"


def test_balance_train_subset_keeps_same_update_budget_across_plate_types():
    dataset = list(range(6))
    subset = torch.utils.data.Subset(dataset, list(range(6)))

    balanced = _balance_train_subset(subset, batch_size=4, target_batch_count=2)
    assert len(balanced) == 8
    assert list(balanced.indices) == [0, 1, 2, 3, 4, 5, 0, 1]


def test_evaluation_metrics_are_reported():
    metrics = evaluate_predictions(["AB12", "CD34"], ["AB12", "CD99"])
    assert metrics["exact_accuracy"] == 0.5
    assert metrics["character_accuracy"] > 0
    assert metrics["character_error_rate"] >= 0


def test_evaluate_can_return_loss_and_decoding_metrics():
    class FixedModel(torch.nn.Module):
        def forward(self, images):
            logits = torch.full((images.shape[0], 4, len(VOCAB) + 1), -10.0)
            logits[:, 0, 1] = 10.0
            logits[:, 1, 2] = 10.0
            logits[:, 2, 0] = 10.0
            logits[:, 3, 0] = 10.0
            return logits

    loader = [
        (
            torch.zeros(1, 3, 64, 288),
            [[1, 2]],
        )
    ]

    metrics = evaluate(FixedModel(), loader, return_metrics=True)

    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["exact_accuracy"] == 1.0
    assert metrics["character_accuracy"] == 1.0
    assert metrics["character_error_rate"] == 0.0


def test_named_experiment_config_is_loaded():
    config = load_experiment_config("config.example.yaml")
    assert config.model.name == "resnet18"
    assert config.training.workers == 4
    assert config.model.pretrained is True


def test_grouped_experiment_config_is_normalized(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
mode: train

data:
  root: ./data
  dataset_version: local-v1

model:
  name: resnet18
  pretrained: true
  target_size: [64, 288]
  double_line_target_size: [64, 128]
  single_line_target_size: [64, 288]
  plate_type_split: true
  balance_plate_type_updates: true
  hidden_size: 64

training:
  epochs: 10
  seed: 42
  batch_size: 32
  workers: 4
  freeze_backbone_epochs: 0

optimizer:
  learning_rate: 0.0003
  weight_decay: 0.0001
""".strip(),
        encoding="utf-8",
    )

    config = load_experiment_config(config_path)
    assert config.data.root == "./data"
    assert config.data.dataset_version == "local-v1"
    assert config.model.name == "resnet18"
    assert tuple(config.model.target_size) == (64, 288)
    assert tuple(config.model.double_line_target_size) == (64, 128)
    assert tuple(config.model.single_line_target_size) == (64, 288)
    assert config.training.epochs == 10
    assert config.optimizer.learning_rate == 0.0003
    assert config.optimizer.weight_decay == 0.0001


def test_experiment_paths_keep_outputs_beside_config(tmp_path):
    config_path = tmp_path / "experiment" / "config.yaml"
    paths = experiment_paths(config_path)

    assert paths["directory"] == config_path.parent.resolve()
    assert paths["latest_checkpoint"] == config_path.parent.resolve() / "latest.pt"
    assert paths["best_checkpoint"] == config_path.parent.resolve() / "best.pt"
    assert paths["tensorboard"] == config_path.parent.resolve() / "tensorboard"


def test_split_training_writes_tensorboard_logs_for_each_model(tmp_path):
    data_root = tmp_path / "data"
    train_dir = data_root / "train"
    train_dir.mkdir(parents=True)

    for idx, (name, size) in enumerate(
        [
            ("double_0.png", (360, 200)),
            ("double_1.png", (400, 220)),
            ("single_0.png", (400, 80)),
            ("single_1.png", (440, 100)),
        ]
    ):
        image = Image.new("RGB", size, color=(idx * 10, idx * 20, idx * 30))
        image.save(train_dir / name)

    csv_rows = "path,label\n" + "\n".join(
        [
            "double_0.png,01<KG>AB12",
            "double_1.png,02<KG>CD34",
            "single_0.png,03<KG>EF56",
            "single_1.png,04<KG>GH78",
        ]
    )
    (data_root / "train.csv").write_text(csv_rows, encoding="utf-8")

    log_dir = tmp_path / "tb_logs"
    config = ExperimentConfig.from_document(
        {
            "mode": "train",
            "data": {"root": str(data_root), "dataset_version": "local-v1"},
            "model": {
                "name": "resnet18",
                "pretrained": False,
                "target_size": [64, 288],
                "double_line_target_size": [64, 288],
                "single_line_target_size": [64, 160],
                "plate_type_split": True,
                "balance_plate_type_updates": True,
                "hidden_size": 64,
            },
            "training": {
                "epochs": 1,
                "batch_size": 1,
                "workers": 1,
                "freeze_backbone_epochs": 0,
                "seed": 7,
            },
            "optimizer": {"learning_rate": 1e-4, "weight_decay": 1e-4},
        }
    )
    train_plate_type_split(
        data_root=str(data_root),
        transform=None,
        config=config,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        log_dir=str(log_dir),
        seed=7,
        strict_labels=True,
    )

    assert (log_dir / "double_line").exists()
    assert (log_dir / "single_line").exists()
    assert any((log_dir / "double_line").iterdir())
    assert any((log_dir / "single_line").iterdir())


def test_multi_experiment_config_is_rejected(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("experiments:\n  baseline:\n    epochs: 1\n", encoding="utf-8")

    try:
        load_experiment_config(config_path)
    except ValueError as exc:
        assert "one experiment" in str(exc)
    else:
        raise AssertionError("Expected multi-experiment config to be rejected")


def test_checkpoint_round_trip_preserves_training_state_and_metadata(tmp_path):
    model = OCRModel(model_name="resnet18", pretrained=False, num_classes=10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
    metadata = build_run_metadata(model, seed=7, dataset_version="dataset-v1")
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        model,
        optimizer,
        epoch=3,
        path=str(path),
        scheduler=scheduler,
        best_val_loss=0.25,
        metadata=metadata,
    )

    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    assert checkpoint["epoch"] == 3
    assert checkpoint["best_val_loss"] == 0.25
    assert checkpoint["metadata"]["dataset_version"] == "dataset-v1"
    assert checkpoint["metadata"]["vocabulary"] == list(TOKENS)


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

