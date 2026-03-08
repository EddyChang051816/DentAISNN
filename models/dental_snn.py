"""
DentalSNN — Hybrid ANN-SNN architecture for dental radiograph classification.

Architecture overview
---------------------
Stem (ANN)       : ResNet-18 conv1 → bn1 → relu → maxpool
Layer 1 (Spiking): ResNet-18 layer1 + AT-Ternary neuron  (64 ch)
Layer 2 (Spiking): ResNet-18 layer2 + AT-Ternary neuron  (128 ch)
Layer 3 (Spiking): ResNet-18 layer3 + AT-Ternary neuron  (256 ch)
Temporal fusion  : Learnable softmax-weighted sum over T timesteps
Classifier       : Linear(256 → num_classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from spikingjelly.activation_based import functional

from .ternary_node import ATTernaryNode


class SpikingResBlock(nn.Module):
    """Wrap a ResNet stage with an AT-Ternary spiking neuron."""

    def __init__(self, res_layer: nn.Module, channels: int, **node_kwargs):
        super().__init__()
        self.res_layer = res_layer
        self.spike = ATTernaryNode(channels, **node_kwargs)

    def forward(self, x):
        return self.spike(self.res_layer(x))


class DentalSNN(nn.Module):
    """Hybrid ResNet-18 / Ternary-SNN for dental image classification.

    Args:
        num_classes (int): Number of output classes. Default: 4.
        timesteps (int): Number of SNN timesteps *T*. Default: 2.
        pretrained (bool): Use ImageNet-pretrained ResNet-18 stem. Default: True.
    """

    def __init__(self, num_classes: int = 4, timesteps: int = 2,
                 pretrained: bool = True):
        super().__init__()
        self.T = timesteps

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        res18 = models.resnet18(weights=weights)

        # --- ANN stem ---
        self.stem = nn.Sequential(
            res18.conv1, res18.bn1, res18.relu, res18.maxpool
        )

        # --- Spiking layers ---
        self.layer1 = SpikingResBlock(res18.layer1, 64)
        self.layer2 = SpikingResBlock(res18.layer2, 128)
        self.layer3 = SpikingResBlock(res18.layer3, 256)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, num_classes)

        # Learnable temporal weighting
        self.time_weights = nn.Parameter(torch.ones(self.T))

        functional.set_step_mode(self, step_mode="s")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        functional.reset_net(self)

        x = self.stem(x)
        x = self.layer1(x)

        t_w = F.softmax(self.time_weights, dim=0)
        out_sum = 0.0

        for t in range(self.T):
            feat = self.layer3(self.layer2(x))
            feat = torch.flatten(self.avgpool(feat), 1)
            out_sum = out_sum + self.fc(feat) * t_w[t]

        return out_sum
