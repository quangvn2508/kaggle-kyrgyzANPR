import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from kyrgyz_anpr.augmentation import VisionAugmentation
from kyrgyz_anpr.charset import VOCAB
from kyrgyz_anpr.dataset import ANPRDataset, license_plate_collate_fn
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

    for batch_idx, batch in enumerate(loader):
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

        if batch_idx % 20 == 0:
            print(
                f"Batch {batch_idx} | "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / len(loader)


# ----------------------------
# Validation loop
# ----------------------------
@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    total_loss = 0.0

    for images, license_plates in loader:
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

        targets, targets_length = prepare_ctc_targets(license_plates)

        loss = ctc_loss_fn(
            log_probs,
            targets,
            input_lengths,
            targets_length,
        )

        total_loss += loss.item()

    return total_loss / len(loader)


# ----------------------------
# Full training script
# ----------------------------
def _seed_everything(seed=42):
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(model, optimizer, path):
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["epoch"]


def train(model, train_dataset, val_dataset, epochs=10, seed=42, checkpoint_dir=None, resume_path=None):
    _seed_everything(seed)
    if not len(train_dataset):
        raise ValueError("Training dataset is empty.")
    if not len(val_dataset):
        raise ValueError("Validation dataset is empty.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        collate_fn=license_plate_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        collate_fn=license_plate_collate_fn,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    best_val_loss = float("inf")
    start_epoch = 0
    if resume_path and os.path.exists(resume_path):
        start_epoch = load_checkpoint(model, optimizer, resume_path)

    model.to(DEVICE)

    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
        )

        val_loss = evaluate(
            model,
            val_loader,
        )

        if checkpoint_dir is not None:
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch + 1}.pt")
            save_checkpoint(model, optimizer, epoch + 1, checkpoint_path)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = os.path.join(checkpoint_dir, "best.pt")
                save_checkpoint(model, optimizer, epoch + 1, best_path)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Kyrgyz ANPR OCR model.")
    parser.add_argument("--data-root", required=True, help="Dataset root with train.csv and train/ images.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs to train.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory for training checkpoints.")
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from.")
    parser.add_argument("--model-name", default="resnet18", help="Backbone model to use.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _seed_everything(args.seed)
    model = OCRModel(
        model_name=args.model_name,
        pretrained=True,
        num_classes=len(VOCAB) + 1,
    )

    dataset = ANPRDataset(
        data_root=args.data_root,
        transform=VisionAugmentation(),
        target_size=(64, 288),
    )
    train_dataset, val_dataset = random_split(dataset, [0.8, 0.2])

    train(model, train_dataset, val_dataset, epochs=args.epochs, seed=args.seed, checkpoint_dir=args.checkpoint_dir, resume_path=args.resume)
