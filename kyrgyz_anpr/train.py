import argparse
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from kyrgyz_anpr.augmentation import VisionAugmentation
from kyrgyz_anpr.charset import TOKENS, decode
from kyrgyz_anpr.config import experiment_paths, load_experiment_config
from kyrgyz_anpr.dataset import (
    ANPRDataset,
    license_plate_collate_fn,
    split_dataset_by_plate_type,
)
from kyrgyz_anpr.model import OCRModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# Assume these exist
# ----------------------------
# from dataset import MyDataset, collate_fn
# from model import OCRModel
# from tokenizer import encode_labels

# ----------------------------
# CTC loss setup
# ----------------------------

CTC_BLANK = 0
ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK, zero_infinity=True)



def prepare_ctc_targets(license_plates):
    license_plates_sequence = []
    lengths = []

    for license_plate in license_plates:
        license_plates_sequence.extend(license_plate)        # flatten into 1D
        lengths.append(len(license_plate))

    targets = torch.tensor(license_plates_sequence, dtype=torch.long, device=DEVICE)
    targets_length = torch.tensor(lengths, dtype=torch.long, device=DEVICE)

    return targets, targets_length

# ----------------------------
# One training epoch
# ----------------------------
def train_one_epoch(model, loader, optimizer):
    if len(loader) == 0:
        raise ValueError("Training loader is empty; provide at least one sample.")

    model.train()
    model.to(DEVICE)

    total_loss = 0.0

    progress = tqdm(loader, desc="Training", leave=False, dynamic_ncols=True)
    for batch in progress:
        images, license_plates = batch
        images = images.to(DEVICE)

        logits = model(images)
        log_probs = F.log_softmax(logits, dim=-1) # [B, T, C]
        log_probs = log_probs.permute(1, 0, 2) # CTC expects [T, B, C]

        B, T, _ = logits.shape

        # ----------------------------
        # Input lengths (all same T from ViT)
        # ----------------------------
        input_lengths = torch.full(
            size=(B,),
            fill_value=T,
            dtype=torch.long,
            device=DEVICE,
        )

        targets, targets_length = prepare_ctc_targets(license_plates)

        loss = ctc_loss_fn(
            log_probs,
            targets,
            input_lengths,
            targets_length,
        )

        # ----------------------------
        # Backprop
        # ----------------------------
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


# ----------------------------
# Validation loop
# ----------------------------
@torch.no_grad()
def evaluate(model, loader, return_metrics=False):
    model.eval()

    total_loss = 0.0
    predictions = []
    target_texts = []

    progress = tqdm(loader, desc="Validation", leave=False, dynamic_ncols=True)
    for images, license_plates in progress:
        images = images.to(DEVICE)

        logits = model(images)

        log_probs = F.log_softmax(logits, dim=-1)
        log_probs = log_probs.permute(1, 0, 2)

        B, T, _ = logits.shape

        input_lengths = torch.full(
            size=(B,),
            fill_value=T,
            dtype=torch.long,
            device=DEVICE,
        )

        target_indices, targets_length = prepare_ctc_targets(license_plates)

        loss = ctc_loss_fn(
            log_probs,
            target_indices,
            input_lengths,
            targets_length,
        )

        total_loss += loss.item()
        if return_metrics:
            batch_predictions = greedy_decode(logits)
            if isinstance(batch_predictions, str):
                batch_predictions = [batch_predictions]
            predictions.extend(batch_predictions)
            target_texts.extend(decode(plate) for plate in license_plates)
            progress.set_postfix(loss=f"{loss.item():.4f}")

    average_loss = total_loss / len(loader)
    if not return_metrics:
        return average_loss

    return {
        "loss": average_loss,
        **evaluate_predictions(predictions, target_texts),
    }


# ----------------------------
# Full training script
# ----------------------------
def _seed_everything(seed=42):
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_backbone_freeze_policy(model, current_epoch, freeze_epochs=0):
    """Freeze the pretrained backbone for the first N epochs and then release it."""
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return

    if freeze_epochs <= 0:
        backbone.requires_grad_(True)
        return

    backbone.requires_grad_(current_epoch >= freeze_epochs)


def _plate_type_target_size(config, plate_type, fallback=(64, 288)):
    if plate_type == "double_line":
        target_size = config.model.double_line_target_size
    elif plate_type == "single_line":
        target_size = config.model.single_line_target_size
    else:
        target_size = config.model.target_size
    if not target_size:
        target_size = fallback
    return tuple(target_size)


def _balance_train_subset(subset, batch_size=32, target_batch_count=None):
    """Oversample the smaller subset so each plate-type model has a similar update count."""
    if len(subset) == 0:
        return subset

    if target_batch_count is None:
        target_batch_count = max(1, len(subset) // batch_size)

    target_batch_count = max(1, int(target_batch_count))
    target_samples = target_batch_count * batch_size
    if len(subset) >= target_samples:
        return subset

    if hasattr(subset, "dataset") and hasattr(subset, "indices"):
        indices = list(subset.indices)
        repeated = []
        while len(repeated) < target_samples:
            repeated.extend(indices)
        balanced_indices = repeated[:target_samples]
        return torch.utils.data.Subset(subset.dataset, balanced_indices)

    items = list(subset)
    repeated = []
    while len(repeated) < target_samples:
        repeated.extend(items)
    return repeated[:target_samples]


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_run_metadata(model, seed=42, dataset_version=None, config=None):
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "dataset_version": dataset_version,
        "git_commit": _git_commit(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "device": str(DEVICE),
        "model": {
            "class": model.__class__.__name__,
            "model_name": getattr(model, "model_name", None),
            "img_size": list(getattr(model, "img_size", (64, 288))),
            "hidden_size": getattr(model, "hidden_size", None),
            "num_classes": getattr(model, "num_classes", None),
        },
        "vocabulary": list(TOKENS),
        "preprocessing": {"target_size": [64, 288], "normalization": "imagenet"},
        "config": config or {},
    }


def save_checkpoint(
    model,
    optimizer,
    epoch,
    path,
    scheduler=None,
    best_val_loss=float("inf"),
    metadata=None,
):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save(
        {
            "checkpoint_schema_version": 1,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "best_val_loss": best_val_loss,
            "metadata": metadata or build_run_metadata(model),
        },
        path,
    )


def train_plate_type_split(
    data_root,
    transform,
    config,
    checkpoint_dir=None,
    log_dir=None,
    seed=42,
    strict_labels=True,
):
    model_specs = []
    default_target = tuple(config.model.target_size)
    for plate_type in ("double_line", "single_line"):
        target_size = _plate_type_target_size(config, plate_type, default_target)
        dataset = ANPRDataset(
            data_root=data_root,
            transform=transform,
            target_size=target_size,
            strict_labels=strict_labels,
        )
        grouped = split_dataset_by_plate_type(dataset, target_ratio=1.8, tolerance=0.15)
        subset = grouped.get(plate_type)
        if subset is None or len(subset) == 0:
            continue
        if len(subset) < 2:
            print(f"Skipping {plate_type} training: only {len(subset)} sample(s) available.")
            continue

        val_size = max(1, round(len(subset) * 0.2))
        train_size = len(subset) - val_size
        if train_size < 1:
            train_size = 1
            val_size = len(subset) - train_size
        train_subset, val_subset = random_split(
            subset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(seed),
        )
        model = OCRModel(
            model_name=config.model.name,
            pretrained=config.model.pretrained,
            img_size=target_size,
            hidden_size=config.model.hidden_size,
            num_classes=len(TOKENS) + 1,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.optimizer.learning_rate,
            weight_decay=config.optimizer.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
        model_specs.append(
            {
                "plate_type": plate_type,
                "target_size": target_size,
                "model": model,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "train_subset": train_subset,
                "val_subset": val_subset,
            }
        )

    if not model_specs:
        raise ValueError("No examples were found for the configured plate type split.")

    writers = {}
    if log_dir is not None:
        from torch.utils.tensorboard import SummaryWriter

        for spec in model_specs:
            writers[spec["plate_type"]] = SummaryWriter(
                log_dir=os.path.join(log_dir, spec["plate_type"])
            )

    batch_size = config.training.batch_size
    balance_plate_type_updates = config.model.balance_plate_type_updates
    target_batch_count = None
    if balance_plate_type_updates:
        batch_counts = [max(1, len(spec["train_subset"]) // batch_size) for spec in model_specs]
        target_batch_count = max(1, max(batch_counts))

    for epoch in range(config.training.epochs):
        print(f"\nGlobal epoch {epoch + 1}/{config.training.epochs}")
        for spec in model_specs:
            plate_type = spec["plate_type"]
            model = spec["model"]
            optimizer = spec["optimizer"]
            scheduler = spec["scheduler"]
            train_subset = spec["train_subset"]
            val_subset = spec["val_subset"]
            target_size = spec["target_size"]

            if balance_plate_type_updates:
                train_subset = _balance_train_subset(
                    train_subset,
                    batch_size=batch_size,
                    target_batch_count=target_batch_count,
                )
            writer = writers.get(plate_type)

            print(
                f"Training {plate_type} model for epoch {epoch + 1}: "
                f"train={len(train_subset)}, val={len(val_subset)}, target_size={target_size}"
            )

            train_loader = DataLoader(
                train_subset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=config.training.workers,
                collate_fn=license_plate_collate_fn,
            )
            val_loader = DataLoader(
                val_subset,
                batch_size=config.training.batch_size,
                shuffle=False,
                num_workers=config.training.workers,
                collate_fn=license_plate_collate_fn,
            )

            apply_backbone_freeze_policy(model, epoch, config.training.freeze_backbone_epochs)
            train_loss = train_one_epoch(model, train_loader, optimizer)
            validation_metrics = evaluate(model, val_loader, return_metrics=True)
            val_loss = validation_metrics["loss"]
            scheduler.step(val_loss)

            metadata_config = config._flat_dict()
            metadata_config["plate_type"] = plate_type
            metadata = build_run_metadata(
                model,
                seed=seed,
                dataset_version=config.data.dataset_version,
                config=metadata_config,
            )
            if checkpoint_dir is not None:
                plate_checkpoint_dir = os.path.join(checkpoint_dir, plate_type)
                os.makedirs(plate_checkpoint_dir, exist_ok=True)
                checkpoint_path = os.path.join(plate_checkpoint_dir, "latest.pt")
                save_checkpoint(
                    model,
                    optimizer,
                    epoch + 1,
                    checkpoint_path,
                    scheduler=scheduler,
                    best_val_loss=float("inf"),
                    metadata={
                        **metadata,
                        "metrics": {
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "val_exact_accuracy": validation_metrics["exact_accuracy"],
                            "val_character_accuracy": validation_metrics["character_accuracy"],
                            "val_character_error_rate": validation_metrics["character_error_rate"],
                        },
                    },
                )
                if val_loss < float("inf"):
                    best_path = os.path.join(plate_checkpoint_dir, "best.pt")
                    save_checkpoint(
                        model,
                        optimizer,
                        epoch + 1,
                        best_path,
                        scheduler=scheduler,
                        best_val_loss=val_loss,
                        metadata={
                            **metadata,
                            "metrics": {
                                "train_loss": train_loss,
                                "val_loss": val_loss,
                                "val_exact_accuracy": validation_metrics["exact_accuracy"],
                                "val_character_accuracy": validation_metrics["character_accuracy"],
                                "val_character_error_rate": validation_metrics["character_error_rate"],
                            },
                        },
                    )

            if writer is not None:
                writer.add_scalar("loss/train", train_loss, epoch + 1)
                writer.add_scalar("loss/validation", val_loss, epoch + 1)
                writer.add_scalar(
                    "metrics/validation_exact_accuracy",
                    validation_metrics["exact_accuracy"],
                    epoch + 1,
                )
                writer.add_scalar(
                    "metrics/validation_character_accuracy",
                    validation_metrics["character_accuracy"],
                    epoch + 1,
                )
                writer.add_scalar(
                    "metrics/validation_character_error_rate",
                    validation_metrics["character_error_rate"],
                    epoch + 1,
                )
                writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch + 1)

            print(
                f"{plate_type} train loss: {train_loss:.4f} | "
                f"val loss: {val_loss:.4f} | "
                f"exact: {validation_metrics['exact_accuracy']:.4f} | "
                f"char: {validation_metrics['character_accuracy']:.4f} | "
                f"CER: {validation_metrics['character_error_rate']:.4f}"
            )

    for writer in writers.values():
        writer.close()


def train(
    model,
    train_dataset,
    val_dataset,
    epochs=10,
    seed=42,
    checkpoint_dir=None,
    dataset_version=None,
    config=None,
    log_dir=None,
    batch_size=32,
    workers=4,
    learning_rate=3e-4,
    weight_decay=1e-4,
    freeze_backbone_epochs=0,
):
    _seed_everything(seed)
    if not len(train_dataset):
        raise ValueError("Training dataset is empty.")
    if not len(val_dataset):
        raise ValueError("Validation dataset is empty.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=license_plate_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=license_plate_collate_fn,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
    writer = None
    if log_dir is not None:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=log_dir)

    best_val_loss = float("inf")
    metadata = build_run_metadata(
        model, seed=seed, dataset_version=dataset_version, config=config
    )

    model.to(DEVICE)

    for epoch in range(epochs):
        apply_backbone_freeze_policy(model, epoch, freeze_backbone_epochs)

        if freeze_backbone_epochs > 0 and epoch < freeze_backbone_epochs:
            print(f"\nEpoch {epoch + 1}/{epochs} - backbone frozen")
        else:
            print(f"\nEpoch {epoch + 1}/{epochs}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
        )

        validation_metrics = evaluate(
            model,
            val_loader,
            return_metrics=True,
        )
        val_loss = validation_metrics["loss"]
        scheduler.step(val_loss)
        checkpoint_metadata = {
            **metadata,
            "metrics": {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_exact_accuracy": validation_metrics["exact_accuracy"],
                "val_character_accuracy": validation_metrics["character_accuracy"],
                "val_character_error_rate": validation_metrics["character_error_rate"],
            },
        }
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch + 1)
            writer.add_scalar("loss/validation", val_loss, epoch + 1)
            writer.add_scalar(
                "metrics/validation_exact_accuracy",
                validation_metrics["exact_accuracy"],
                epoch + 1,
            )
            writer.add_scalar(
                "metrics/validation_character_accuracy",
                validation_metrics["character_accuracy"],
                epoch + 1,
            )
            writer.add_scalar(
                "metrics/validation_character_error_rate",
                validation_metrics["character_error_rate"],
                epoch + 1,
            )
            writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch + 1)

        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, "latest.pt")
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                checkpoint_path,
                scheduler=scheduler,
                best_val_loss=best_val_loss,
                metadata=checkpoint_metadata,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = os.path.join(checkpoint_dir, "best.pt")
                save_checkpoint(
                    model,
                    optimizer,
                    epoch + 1,
                    best_path,
                    scheduler=scheduler,
                    best_val_loss=best_val_loss,
                    metadata=checkpoint_metadata,
                )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")
        print(
            f"Val Exact:  {validation_metrics['exact_accuracy']:.4f} | "
            f"Val Char: {validation_metrics['character_accuracy']:.4f} | "
            f"Val CER: {validation_metrics['character_error_rate']:.4f}"
        )

    if writer is not None:
        writer.close()


def greedy_decode(logits):
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    if logits.ndim != 3:
        raise ValueError(f"Expected logits with shape [batch, seq_len, classes], got {logits.shape}")

    predictions = []
    for batch_logits in logits:
        indices = torch.argmax(batch_logits, dim=-1).tolist()
        predictions.append(decode(indices))
    return predictions[0] if len(predictions) == 1 else predictions


def evaluate_dataset(model, loader):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for images, plates in loader:
            images = images.to(DEVICE)
            logits = model(images)
            batch_predictions = greedy_decode(logits)
            if isinstance(batch_predictions, str):
                batch_predictions = [batch_predictions]

            for prediction, plate in zip(batch_predictions, plates):
                predictions.append(prediction)
                targets.append(decode(plate))

    metrics = evaluate_predictions(predictions, targets)
    return {"predictions": predictions, "targets": targets, **metrics}


def _levenshtein_distance(source, target):
    if source == target:
        return 0
    if not source:
        return len(target)
    if not target:
        return len(source)

    previous = list(range(len(target) + 1))
    for i, source_char in enumerate(source, start=1):
        current = [i]
        for j, target_char in enumerate(target, start=1):
            insertions = current[j - 1] + 1
            deletions = previous[j] + 1
            substitutions = previous[j - 1] + (source_char != target_char)
            current.append(min(insertions, deletions, substitutions))
        previous = current
    return previous[-1]


def evaluate_predictions(predictions, targets):
    if len(predictions) != len(targets):
        raise ValueError("Predictions and targets must have the same length.")

    exact_matches = 0
    char_matches = 0
    char_total = 0
    total_edit_distance = 0
    total_target_length = 0

    for prediction, target in zip(predictions, targets):
        if prediction == target:
            exact_matches += 1

        pred_chars = list(prediction)
        target_chars = list(target)
        for a, b in zip(pred_chars, target_chars):
            if a == b:
                char_matches += 1
            char_total += 1

        total_edit_distance += _levenshtein_distance(prediction, target)
        total_target_length += max(len(target), 1)

    exact_accuracy = exact_matches / len(targets) if targets else 0.0
    character_accuracy = char_matches / char_total if char_total else 0.0
    character_error_rate = (total_edit_distance / total_target_length) if total_target_length else 0.0

    return {
        "exact_accuracy": exact_accuracy,
        "character_accuracy": character_accuracy,
        "character_error_rate": character_error_rate,
        "num_samples": len(targets),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate the Kyrgyz ANPR OCR model.")
    parser.add_argument("--config", required=True, help="YAML configuration for one experiment.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path for evaluation mode.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if DEVICE.type == "cuda":
        print(f"Using device: {DEVICE} ({torch.cuda.get_device_name(DEVICE)})")
    else:
        print(f"Using device: {DEVICE}")
    config = load_experiment_config(args.config)
    required = (
        config.mode,
        config.data.root,
        config.training.epochs,
        config.training.seed,
        config.model.name,
    )
    if any(value is None for value in required):
        raise ValueError("Missing required configuration values.")
    paths = experiment_paths(args.config)
    _seed_everything(config.training.seed)
    model = OCRModel(
        model_name=config.model.name,
        pretrained=config.model.pretrained,
        img_size=tuple(config.model.target_size),
        hidden_size=config.model.hidden_size,
        num_classes=len(TOKENS) + 1,
    )

    dataset = ANPRDataset(
        data_root=config.data.root,
        transform=VisionAugmentation(),
        target_size=tuple(config.model.target_size),
        strict_labels=True,
    )

    if config.model.plate_type_split:
        train_plate_type_split(
            data_root=config.data.root,
            transform=VisionAugmentation(),
            config=config,
            checkpoint_dir=paths["directory"],
            log_dir=paths["tensorboard"],
            seed=config.training.seed,
            strict_labels=True,
        )
        raise SystemExit(0)

    if config.mode == "eval":
        checkpoint_path = Path(args.checkpoint) if args.checkpoint else paths["best_checkpoint"]
        if not checkpoint_path.exists():
            raise ValueError(f"Checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        loader = DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=config.training.workers,
            collate_fn=license_plate_collate_fn,
        )
        metrics = evaluate_dataset(model, loader)
        print(metrics)
    else:
        train_dataset, val_dataset = random_split(
            dataset,
            [0.8, 0.2],
            generator=torch.Generator().manual_seed(config.training.seed),
        )
        train(
            model,
            train_dataset,
            val_dataset,
            epochs=config.training.epochs,
            seed=config.training.seed,
            checkpoint_dir=paths["directory"],
            dataset_version=config.data.dataset_version,
            config=config,
            log_dir=paths["tensorboard"],
            batch_size=config.training.batch_size,
            workers=config.training.workers,
            learning_rate=config.optimizer.learning_rate,
            weight_decay=config.optimizer.weight_decay,
            freeze_backbone_epochs=config.training.freeze_backbone_epochs,
        )
