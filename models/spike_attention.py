"""
Spike Self-Attention (SSA) — channel-wise recalibration for spike tensors.

Applies squeeze-and-excitation style attention on spiking feature maps
to amplify informative channels and suppress noisy ones.
"""

import torch.nn as nn


class SpikeSelfAttention(nn.Module):
    """Channel attention block tailored for spike feature maps.

    Architecture:
        AdaptiveAvgPool2d → Conv1x1 (squeeze) → ReLU → Conv1x1 (excite) → Sigmoid

    Args:
        channels (int): Number of input channels.
        reduction (int): Channel squeeze ratio. Default: 8.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(mid, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, spike):
        """
        Args:
            spike: Tensor of shape (B, C, H, W).
        Returns:
            Attention-weighted spike tensor of the same shape.
        """
        return spike * self.attn(spike)
