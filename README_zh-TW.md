# DentAISNN 🦷⚡

> **[English README](README.md)**

**基於自適應閾值三元脈衝神經元的混合 ANN-SNN 牙科放射影像分類框架**

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 概述

DentAISNN 是一個混合式架構，結合預訓練 ResNet-18 前端（ANN）與新穎的**自適應閾值三元脈衝神經元**（AT-TernaryNode），實現節能的牙科影像分類。模型輸出三元脈衝 `{0, 1, 2}`，相較於傳統二元脈衝，能在更少的時間步內編碼更豐富的資訊。

### 主要特色

- **三元脈衝神經元** — 雙閾值發放機制，兩個閾值皆配備平滑代理梯度。
- **逐通道可學習參數** — 每個特徵圖通道擁有自適應膜時間常數（τ）與發放閾值。
- **脈衝自注意力機制（SSA）** — 直接作用於脈衝張量的通道級 Squeeze-and-Excitation 注意力。
- **時間融合** — 基於可學習 softmax 權重的跨時間步加權聚合。
- **能耗正則化** — 脈衝率懲罰項，鼓勵稀疏、節能的脈衝發放。

## 模型架構

```
輸入影像 (224×224×3)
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
  ║  時間迴圈  (t = 0 … T-1)               ║
  ║  ┌──────────────┐                       ║
  ║  │   Layer 2    │  layer2 → AT-Ternary  ║
  ║  └──────┬───────┘        (128 ch)       ║
  ║  ┌──────▼───────┐                       ║
  ║  │   Layer 3    │  layer3 → AT-Ternary  ║
  ║  └──────┬───────┘        (256 ch)       ║
  ║         │                               ║
  ║    AvgPool → FC → 加權求和              ║
  ╚═════════════════════════════════════════╝
        │
      Logits (num_classes)
```

## 安裝

```bash
git clone https://github.com/EddyChang051816/DentAISNN.git
cd DentAISNN
pip install -r requirements.txt
```

> **注意：** 需要安裝 [SpikingJelly](https://github.com/fangwei123456/spikingjelly)，可透過 `pip install spikingjelly` 安裝。

## 資料集準備

請將牙科放射影像資料集整理為 **ImageFolder** 格式：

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

## 快速開始

### 訓練

```bash
python train.py --data_root ./dataset --num_epochs 100 --lr 4e-4
```

所有參數皆為選填，預設值定義於 `configs/default.py`。

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--data_root` | `./dataset` | 資料集根目錄 |
| `--batch_size` | `16` | 批次大小 |
| `--num_epochs` | `100` | 訓練 epoch 數 |
| `--lr` | `4e-4` | 學習率 |
| `--timesteps` | `2` | SNN 時間步數 (T) |
| `--lambda_energy` | `1e-4` | 能耗正則化權重 |
| `--save_dir` | `./outputs` | 模型存檔與日誌輸出目錄 |

### 推論

```bash
# 單張影像
python inference.py \
    --image path/to/xray.jpg \
    --checkpoint outputs/best_dental_snn.pth \
    --class_names healthy mild moderate severe

# 批次推論（整個資料夾）
python inference.py \
    --image_dir path/to/folder/ \
    --checkpoint outputs/best_dental_snn.pth \
    --class_names healthy mild moderate severe
```

### 視覺化訓練曲線

```bash
python -m utils.visualize --log outputs/training_log.xlsx --save curve.png
```

## 專案結構

```
DentAISNN/
├── configs/
│   ├── __init__.py
│   └── default.py          # 超參數與路徑設定
├── models/
│   ├── __init__.py
│   ├── dental_snn.py       # 主模型 (DentalSNN)
│   ├── ternary_node.py     # AT-TernaryNode 與代理梯度
│   └── spike_attention.py  # 脈衝自注意力機制 (SSA)
├── utils/
│   ├── __init__.py
│   └── visualize.py        # 訓練曲線繪圖工具
├── train.py                # 訓練入口
├── inference.py            # 推論入口
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## 技術細節

### AT-Ternary 神經元

神經元維護膜電位 *v*，並發放三元脈衝：

$$
s = \begin{cases} 0, & v \le v\_{\theta\_1} \\\ 1, & v\_{\theta\_1} < v \le v\_{\theta\_2} \\\ 2, & v > v\_{\theta\_2} \end{cases}
$$

其中 $v\_{\theta\_1} = v\_{\rm base} \cdot \sigma(w\_{\rm scale})$ 為逐通道自適應閾值，$v\_{\theta\_2} = \beta \cdot v\_{\theta\_1}$。

**代理梯度**用於反向傳播通過不可微分的閾值函數：

$$
\frac{\partial s}{\partial v} \approx \sum\_{i \in \\{1,2\\}} \frac{\alpha}{2(1 + \alpha \| v - v\_{\theta\_i} \|)^2}
$$

### 能耗正則化

總損失：

$$
\mathcal{L} = \mathcal{L}\_{\rm CE} + \lambda \sum\_l \bar{s}\_l
$$

其中 $\bar{s}\_l$ 為第 *l* 層的平均脈衝發放率。

## 實驗結果

> *（請在此補充你的實驗結果 — 準確率、F1-score、混淆矩陣等）*

## 引用

如果此專案對您的研究有幫助，請考慮引用：

```bibtex
@misc{dentaisnn2025,
  title   = {DentAISNN: Hybrid ANN-SNN for Dental Radiograph Classification},
  author  = {Li-Hsin Chang},
  year    = {2025},
  url     = {https://github.com/EddyChang051816/DentAISNN}
}
```

## 授權條款

本專案採用 MIT 授權 — 詳見 [LICENSE](LICENSE) 檔案。

## 致謝

- [SpikingJelly](https://github.com/fangwei123456/spikingjelly) — 脈衝神經網路框架
- [torchvision](https://pytorch.org/vision/) — 預訓練 ResNet-18 骨幹網路
