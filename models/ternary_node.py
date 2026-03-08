"""
Adaptive-Threshold Ternary Spiking Neuron (AT-TernaryNode).

Features:
    * Ternary output {0, 1, 2} with two learnable firing thresholds.
    * Per-channel learnable membrane time-constant (tau).
    * Surrogate gradient for both thresholds (smooth approximation).
    * Integrated Spike Self-Attention for channel recalibration.
    * Energy counter for spike-rate regularisation.
"""

import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron

from .spike_attention import SpikeSelfAttention


# ------------------------------------------------------------------
# Ternary Surrogate Gradient
# ------------------------------------------------------------------
class TernarySurrogate(torch.autograd.Function):
    """Custom autograd function with dual-threshold surrogate gradient.

    Forward:  output = 0  if v <= v_th1
                      = 1  if v_th1 < v <= v_th2
                      = 2  if v > v_th2

    Backward: smooth surrogate  α / (2 (1 + α|v - th|)^2)  for each th.
    """

    @staticmethod
    def forward(ctx, input, v_th1, v_th2, alpha):
        ctx.save_for_backward(input, v_th1, v_th2)
        ctx.alpha = alpha
        out = torch.zeros_like(input)
        out[input > v_th1] = 1.0
        out[input > v_th2] = 2.0
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, v_th1, v_th2 = ctx.saved_tensors

        def _surrogate(x, th):
            return ctx.alpha / (2 * (1 + ctx.alpha * torch.abs(x - th)) ** 2)

        grad_input = grad_output * (_surrogate(input, v_th1) + _surrogate(input, v_th2))
        return grad_input, None, None, None


# ------------------------------------------------------------------
# AT-Ternary Node
# ------------------------------------------------------------------
class ATTernaryNode(neuron.LIFNode):
    """Adaptive-Threshold Ternary LIF neuron with SSA.

    Args:
        channels (int): Feature-map channel count (for per-channel params).
        v_th1 (float): Base primary threshold. Default: 1.0.
        beta (float): Multiplier for secondary threshold (v_th2 = beta * v_th1).
            Default: 2.0.
        alpha (float): Surrogate gradient sharpness. Default: 2.0.
    """

    def __init__(self, channels: int, v_th1: float = 1.0,
                 beta: float = 2.0, alpha: float = 2.0):
        super().__init__(v_threshold=v_th1)

        self.v_th1_base = v_th1
        self.beta = beta
        self.alpha = alpha

        # Learnable per-channel parameters
        self.tau_channels = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.8)
        self.threshold_scale = nn.Parameter(torch.ones(1, channels, 1, 1))

        # Channel attention on spikes
        self.ssa = SpikeSelfAttention(channels)

        # Accumulator for energy regularisation
        self.register_buffer("spike_counter", torch.tensor(0.0))

    # ----- internal helpers -----
    def _effective_thresholds(self):
        v_th1 = self.v_th1_base * torch.sigmoid(self.threshold_scale)
        v_th2 = self.beta * v_th1
        return v_th1, v_th2

    def spiking(self):
        v_th1, v_th2 = self._effective_thresholds()
        spike = TernarySurrogate.apply(self.v, v_th1, v_th2, self.alpha)
        spike = self.ssa(spike)
        self.spike_counter += spike.detach().mean()
        return spike

    # ----- main forward -----
    def forward(self, x):
        tau = torch.sigmoid(self.tau_channels)
        self.v = self.v * tau + x

        spike = self.spiking()

        # Soft reset
        v_th1, v_th2 = self._effective_thresholds()
        reset_val = (spike == 1).float() * v_th1 + (spike == 2).float() * v_th2
        self.v = self.v - reset_val

        return spike

    def get_energy(self):
        """Return accumulated spike count for energy loss."""
        return self.spike_counter
