"""
Plotting utilities for training logs.

Usage:
    python -m utils.visualize --log outputs/training_log.xlsx
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt


def plot_training_curves(log_path: str, save_path: str = None):
    """Plot loss and accuracy curves from a training log Excel file."""
    df = pd.read_excel(log_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss
    axes[0].plot(df["epoch"], df["train_loss"], label="Train")
    axes[0].plot(df["epoch"], df["val_loss"], label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(df["epoch"], df["train_acc"], label="Train")
    axes[1].plot(df["epoch"], df["val_acc"], label="Val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curve")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=str, required=True)
    p.add_argument("--save", type=str, default=None)
    args = p.parse_args()
    plot_training_curves(args.log, args.save)
