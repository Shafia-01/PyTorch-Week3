# PyTorch Week 3 - Deep Learning Models

This repository contains implementations of deep learning models from scratch using PyTorch, focusing on ResNet-18 and Transformer architectures.

## 📁 Project Structure

```
PyTorch-Week3/
├── data/
│   ├── cifar-10-batches-py/     # CIFAR-10 dataset files
│   │   ├── batches.meta
│   │   ├── data_batch_1-5       # Training batches
│   │   ├── test_batch           # Test batch
│   │   └── readme.html
│   └── cifar-10-python.tar.gz  # Original dataset archive
├── models/
│   ├── resnet18.py              # ResNet-18 implementation from scratch
│   ├── train_resnet.py          # Training script for ResNet-18 on CIFAR-10
│   ├── transformer.py           # Transformer encoder-decoder implementation
│   ├── train_transformer.py     # Training script for Transformer
│   ├── gradcam_resnet.py        # GradCAM visualization for ResNet
│   └── preds_grid.py            # Prediction grid visualization
├── runs/
│   ├── cls/                     # Classification outputs (ResNet)
│   │   ├── best_resnet18.pth    # Best model checkpoint
│   │   ├── curves_cls.png       # Training curves
│   │   ├── confusion_matrix.png # Confusion matrix
│   │   ├── gradcam_*.png        # GradCAM visualizations
│   │   ├── preds_grid.png       # Correct predictions grid
│   │   └── miscls_grid.png      # Misclassified predictions grid
│   └── mt/                      # Machine Translation outputs (Transformer)
│       ├── best_transformer.pth # Best model checkpoint
│       ├── curves_mt.png        # Training curves
│       ├── attention_layerL_head0.png # Attention visualizations
│       ├── bleu_report.png      # BLEU score analysis
│       ├── decodes_table.png    # Translation examples
│       └── masks_demo.png       # Attention masks demo
├── report/
│   ├── Comprehensive Report.md  # Detailed analysis report
│   └── Visual Report.pdf        # Visual analysis report
└── README.md                    # This file
```

## 🚀 Quick Start

### ResNet-18 Training on CIFAR-10

```bash
cd models
python train_resnet.py
```

**Features:**
- ✅ ResNet-18 implementation from scratch using only PyTorch primitives
- ✅ Automatic GPU/CPU detection
- ✅ Data augmentation (random crop, horizontal flip)
- ✅ Learning rate scheduling (Cosine Annealing)
- ✅ Model checkpointing (saves best model)
- ✅ Training curves and confusion matrix visualization
- ✅ Windows-compatible multiprocessing

### Transformer Training

```bash
cd models
python train_transformer.py
```

## 🧠 Model Implementations

### ResNet-18 (`resnet18.py`)
- **Architecture**: Basic residual blocks with skip connections
- **Adapted for**: CIFAR-10 (32×32 images)
- **Features**: 
  - Batch normalization and ReLU activations
  - Identity shortcuts for residual learning
  - Configurable number of classes

### Transformer (`transformer.py`)
- **Architecture**: Encoder-decoder with multi-head self-attention
- **Features**:
  - Sinusoidal positional encoding
  - Multi-head attention with visualization support
  - Feed-forward networks
  - Greedy decoding with attention map returns

## 📊 Training Configuration

### ResNet-18 Default Settings
- **Dataset**: CIFAR-10 (50,000 train + 10,000 test images)
- **Batch Size**: 64 (train), 100 (test)
- **Epochs**: 3 (quick run)
- **Optimizer**: SGD (lr=0.01, momentum=0.9, weight_decay=5e-4)
- **Scheduler**: Cosine Annealing LR
- **Device**: Auto-detects CUDA/CPU

### Data Augmentation
- Random crop (32×32 with padding=4)
- Random horizontal flip
- Normalization: mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)

## 📈 Outputs

Training generates several outputs in `runs/cls/`:
- `best_resnet18.pth` - Best model checkpoint
- `curves_cls.png` - Training/validation curves
- `confusion_matrix.png` - Normalized confusion matrix

## 🛠️ Requirements

```bash
pip install torch torchvision matplotlib scikit-learn numpy
```

## 📝 Key Features

- **From Scratch**: All models implemented using only PyTorch primitives
- **Educational**: Well-documented code with clear structure
- **Visualization**: Comprehensive plotting and analysis tools
- **Cross-Platform**: Windows-compatible with proper multiprocessing
- **Modular**: Clean separation of model definitions and training scripts

## 🎯 Learning Objectives

This project demonstrates:
- Deep residual networks and skip connections
- Transformer architecture fundamentals
- Training loop implementation
- Model checkpointing and visualization
- PyTorch best practices
