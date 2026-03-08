"""
Training script for DentalSNN.

Usage:
    python train.py                          # use default config
    python train.py --data_root ./my_data    # override data path
    python train.py --num_epochs 50 --lr 1e-3
"""

import argparse
import os
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from configs import Config
from models import DentalSNN


def parse_args():
    p = argparse.ArgumentParser(description="Train DentalSNN")
    p.add_argument("--data_root", type=str, default=Config.data_root)
    p.add_argument("--batch_size", type=int, default=Config.batch_size)
    p.add_argument("--num_epochs", type=int, default=Config.num_epochs)
    p.add_argument("--lr", type=float, default=Config.learning_rate)
    p.add_argument("--timesteps", type=int, default=Config.timesteps)
    p.add_argument("--lambda_energy", type=float, default=Config.lambda_energy)
    p.add_argument("--save_dir", type=str, default=Config.save_dir)
    p.add_argument("--num_workers", type=int, default=Config.num_workers)
    return p.parse_args()


def build_dataloaders(data_root: str, batch_size: int, num_workers: int):
    """Create train / val dataloaders from an ImageFolder layout."""
    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize((Config.image_size, Config.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
        "val": transforms.Compose([
            transforms.Resize((Config.image_size, Config.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ]),
    }

    image_datasets = {
        split: datasets.ImageFolder(
            os.path.join(data_root, split), data_transforms[split]
        )
        for split in ["train", "val"]
    }

    dataloaders = {
        split: DataLoader(
            image_datasets[split],
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
        )
        for split in ["train", "val"]
    }

    return dataloaders, image_datasets


def train_one_epoch(model, dataloader, criterion, optimizer,
                    device, lambda_energy):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    n_samples = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Energy regularisation
        energy = sum(
            m.get_energy() for m in model.modules() if hasattr(m, "get_energy")
        )
        loss = loss + lambda_energy * energy

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        running_corrects += (outputs.argmax(1) == labels).sum().item()
        n_samples += inputs.size(0)

    return running_loss / n_samples, running_corrects / n_samples


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, lambda_energy):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    n_samples = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        energy = sum(
            m.get_energy() for m in model.modules() if hasattr(m, "get_energy")
        )
        loss = loss + lambda_energy * energy

        running_loss += loss.item() * inputs.size(0)
        running_corrects += (outputs.argmax(1) == labels).sum().item()
        n_samples += inputs.size(0)

    return running_loss / n_samples, running_corrects / n_samples


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    # Data
    dataloaders, image_datasets = build_dataloaders(
        args.data_root, args.batch_size, args.num_workers
    )
    class_names = image_datasets["train"].classes
    print(f"Classes: {class_names}")
    print(f"Train: {len(image_datasets['train'])}  |  Val: {len(image_datasets['val'])}")

    # Model
    model = DentalSNN(
        num_classes=len(class_names),
        timesteps=args.timesteps,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    # Training loop
    history = []
    best_acc = 0.0
    t0 = time.time()

    print(f"\nTraining on {device} for {args.num_epochs} epochs ...\n")

    for epoch in range(args.num_epochs):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, dataloaders["train"], criterion, optimizer,
            device, args.lambda_energy,
        )
        val_loss, val_acc = evaluate(
            model, dataloaders["val"], criterion, device, args.lambda_energy,
        )
        scheduler.step()

        elapsed = time.time() - epoch_start
        print(
            f"Epoch {epoch:3d}/{args.num_epochs}  "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  |  "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  "
            f"({elapsed:.1f}s)"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "epoch_sec": elapsed,
        })

        if val_acc > best_acc:
            best_acc = val_acc
            ckpt_path = os.path.join(args.save_dir, Config.best_model_name)
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ↑ Best model saved ({best_acc:.4f})")

    total_min = (time.time() - t0) / 60
    print(f"\nDone. Total time: {total_min:.1f} min  |  Best val acc: {best_acc:.4f}")

    log_path = os.path.join(args.save_dir, Config.log_name)
    pd.DataFrame(history).to_excel(log_path, index=False)
    print(f"Training log saved → {log_path}")


if __name__ == "__main__":
    main()
