# DentAISNN 🦷⚡

> **[繁體中文版 README](README_zh-TW.md)**

**A Hybrid ANN-SNN Framework for Dental Radiograph Classification Using Adaptive-Threshold Ternary Spiking Neurons**

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

DentAISNN is a hybrid architecture that combines a pretrained ResNet-18 stem (ANN) with novel **Adaptive-Threshold Ternary Spiking Neurons** (AT-TernaryNode) for energy-efficient dental image classification. The model emits ternary spikes `{0, 1, 2}` instead of traditional binary spikes, enabling richer information encoding with fewer timesteps.

### Key Features

- **Ternary Spiking Neuron** — dual-threshold firing mechanism with smooth surrogate gradients for both thresholds.
- **Per-Channel Learnable Parameters** — adaptive membrane time-constant (τ) and firing threshold per feature-map channel.
- **Spike Self-Attention (SSA)** — channel-wise squeeze-and-excitation attention applied directly on spike tensors.
- **Temporal Fusion** — learnable softmax-weighted aggregation across SNN timesteps.
- **Energy Regularisation** — spike-rate penalty term to encourage sparse, energy-efficient spiking.

## Architecture

```
Input Image (224×224×3)
        │
   ┌────▼────┐
   │  Stem   │  ResNet-18 conv1 → bn1 → relu → maxpool  (ANN)
   └────┬────┘
        │
   ┌────▼──────────┐
   │   Layer 1     │  ResNet-18 layer1 → AT-TernaryNode (64 ch)
   └────┬──────────┘
        │
  ╔═════▼═══════════════════════════════════╗
  ║  Temporal Loop  (t = 0 … T-1)          ║
  ║  ┌──────────────┐                       ║
  ║  │   Layer 2    │  layer2 → AT-Ternary  ║
  ║  └──────┬───────┘        (128 ch)       ║
  ║  ┌──────▼───────┐                       ║
  ║  │   Layer 3    │  layer3 → AT-Ternary  ║
  ║  └──────┬───────┘        (256 ch)       ║
  ║         │                               ║
  ║    AvgPool → FC → weighted sum          ║
  ╚═════════════════════════════════════════╝
        │
      Logits (num_classes)
```

## Installation

```bash
git clone https://github.com/EddyChang051816/DentAISNN.git
cd DentAISNN
pip install -r requirements.txt
```

> **Note:** [SpikingJelly](https://github.com/fangwei123456/spikingjelly) is required. Install via `pip install spikingjelly`.

## Dataset Preparation

Organise your dental radiograph dataset in **ImageFolder** format:

```
dataset/
├── train/
│   ├── class_0/
│   │   ├── img001.jpg
│   │   └── ...
│   ├── class_1/
│   ├── class_2/
│   └── class_3/
└── val/
    ├── class_0/
    ├── class_1/
    ├── class_2/
    └── class_3/
```

## Quick Start

### Training

```bash
python train.py --data_root ./dataset --num_epochs 100 --lr 4e-4
```

All arguments are optional — defaults are defined in `configs/default.py`.

| Argument | Default | Description |
|---|---|---|
| `--data_root` | `./dataset` | Root directory of the dataset |
| `--batch_size` | `16` | Batch size |
| `--num_epochs` | `100` | Number of training epochs |
| `--lr` | `4e-4` | Learning rate |
| `--timesteps` | `2` | SNN timesteps (T) |
| `--lambda_energy` | `1e-4` | Energy regularisation weight |
| `--save_dir` | `./outputs` | Directory for checkpoints and logs |

### Inference

```bash
# Single image
python inference.py \
    --image path/to/xray.jpg \
    --checkpoint outputs/best_dental_snn.pth \
    --class_names healthy mild moderate severe

# Batch inference on a folder
python inference.py \
    --image_dir path/to/folder/ \
    --checkpoint outputs/best_dental_snn.pth \
    --class_names healthy mild moderate severe
```

### Visualise Training Curves

```bash
python -m utils.visualize --log outputs/training_log.xlsx --save curve.png
```

## Project Structure

```
DentAISNN/
├── configs/
│   ├── __init__.py
│   └── default.py          # Hyperparameters & paths
├── models/
│   ├── __init__.py
│   ├── dental_snn.py       # Main model (DentalSNN)
│   ├── ternary_node.py     # AT-TernaryNode & surrogate gradient
│   └── spike_attention.py  # Spike Self-Attention (SSA)
├── utils/
│   ├── __init__.py
│   └── visualize.py        # Training curve plots
├── train.py                # Training entry point
├── inference.py            # Inference entry point
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Technical Details

### AT-Ternary Neuron

The neuron maintains a membrane potential *v* and fires ternary spikes:

$$
s = \begin{cases} 0, & v \le v\_{\theta\_1} \\\ 1, & v\_{\theta\_1} < v \le v\_{\theta\_2} \\\ 2, & v > v\_{\theta\_2} \end{cases}
$$

where $v\_{\theta\_1} = v\_{\rm base} \cdot \sigma(w\_{\rm scale})$ is adaptive per channel and $v\_{\theta\_2} = \beta \cdot v\_{\theta\_1}$.

**Surrogate gradient** for backpropagation through the non-differentiable threshold:

$$
\frac{\partial s}{\partial v} \approx \sum\_{i \in \\{1,2\\}} \frac{\alpha}{2(1 + \alpha \| v - v\_{\theta\_i} \|)^2}
$$

### Energy Regularisation

Total loss:

$$
\mathcal{L} = \mathcal{L}\_{\rm CE} + \lambda \sum\_l \bar{s}\_l
$$

where $\bar{s}\_l$ is the mean spike rate of layer *l*.

## Results

> *(Add your experimental results here — accuracy, F1-score, confusion matrices, etc.)*

## Citation

If you find this work useful, please consider citing:

```bibtex
@misc{dentaisnn2025,
  title   = {DentAISNN: Hybrid ANN-SNN for Dental Radiograph Classification},
  author  = {Li-Hsin Chang},
  year    = {2025},
  url     = {https://github.com/EddyChang051816/DentAISNN}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgements

- [SpikingJelly](https://github.com/fangwei123456/spikingjelly) — spiking neural network framework
- [torchvision](https://pytorch.org/vision/) — pretrained ResNet-18 backbone
