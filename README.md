# MNIST Classification - Progressive Model Development

This repository contains a progressive approach to building an efficient CNN for MNIST digit classification, demonstrating iterative improvements from a basic architecture to an optimized model achieving 99.48% test accuracy with less than 8K parameters.

## Table of Contents
- [Overview](#overview)
- [Models](#models)
  - [Model 1: Basic CNN](#model-1-basic-cnn)
  - [Model 2: Regularization & GAP](#model-2-regularization--gap)
  - [Model 3: Optimized Architecture with Advanced Training](#model-3-optimized-architecture-with-advanced-training)
- [Training Configurations](#training-configurations)
- [Results Summary](#results-summary)
- [Key Learnings](#key-learnings)
- [Usage](#usage)

---

## Overview

This project demonstrates a systematic approach to building and optimizing a CNN for MNIST classification:
- **Step 1-3 (Model 1)**: Basic CNN architecture
- **Step 4-6 (Model 2)**: Added Batch Normalization, Dropout, and Global Average Pooling
- **Step 7-10 (Model 3)**: Optimized architecture with data augmentation and advanced LR scheduling

All models maintain the constraint of **less than 8K parameters** while progressively improving accuracy.

---

## Models

### Model 1: Basic CNN
**File**: `model_1.py` | **Trainer**: `train.py`

#### Architecture
```
Total Parameters: 7,484
├── Input Block
│   └── Conv2d(1→8, 3x3) + ReLU                    [28×28 → 26×26]
├── Convolution Block 1
│   ├── Conv2d(8→8, 3x3) + ReLU                    [26×26 → 24×24]
│   └── Conv2d(8→8, 3x3) + ReLU                    [24×24 → 22×22]
├── Transition Block 1
│   ├── MaxPool2d(2×2)                             [22×22 → 11×11]
│   └── Conv2d(8→8, 1x1) + ReLU                    [11×11 → 11×11]
├── Convolution Block 2
│   ├── Conv2d(8→8, 3x3) + ReLU                    [11×11 → 9×9]
│   └── Conv2d(8→10, 3x3) + ReLU                   [9×9 → 7×7]
└── Output Block
    └── Conv2d(10→10, 7x7)                         [7×7 → 1×1]
```

#### Training Configuration
- **Optimizer**: SGD (lr=0.01, momentum=0.9)
- **Epochs**: 20
- **Batch Size**: 128
- **Augmentation**: None
- **Regularization**: None

#### Results
| Epoch | Train Accuracy | Test Accuracy | Test Loss |
|-------|---------------|---------------|-----------|
| 0     | 71.89%        | 96.45%        | 0.1136    |
| 5     | 98.47%        | 98.35%        | 0.0516    |
| 10    | 98.91%        | 98.49%        | 0.0488    |
| 15    | 99.15%        | 98.53%        | 0.0463    |
| 19    | 99.33%        | **98.66%**    | 0.0497    |

#### Key Observations
- ✅ Simple baseline architecture
- ✅ Fast training (36-38 it/s)
- ❌ No regularization → potential overfitting (train: 99.33%, test: 98.66%)
- ❌ No BatchNorm → slower convergence
- ❌ Uses large 7×7 kernel for output instead of GAP

---

### Model 2: Regularization & GAP
**File**: `model_2.py` | **Trainer**: `train.py`

#### Architecture
```
Total Parameters: 7,110
├── Input Block
│   └── Conv2d(1→10, 3x3) + BatchNorm + ReLU + Dropout(0.08)    [28×28 → 26×26]
├── Convolution Block 1
│   ├── Conv2d(10→10, 3x3) + BatchNorm + ReLU + Dropout         [26×26 → 24×24]
│   └── Conv2d(10→20, 3x3) + BatchNorm + ReLU + Dropout         [24×24 → 22×22]
├── Transition Block 1
│   ├── MaxPool2d(2×2)                                          [22×22 → 11×11]
│   └── Conv2d(20→10, 1x1) + BatchNorm + ReLU + Dropout         [11×11 → 11×11]
├── Convolution Block 2
│   ├── Conv2d(10→10, 3x3) + BatchNorm + ReLU + Dropout         [11×11 → 9×9]
│   ├── Conv2d(10→20, 3x3) + BatchNorm + ReLU + Dropout         [9×9 → 7×7]
│   ├── Conv2d(20→10, 1x1) + BatchNorm + ReLU + Dropout         [7×7 → 7×7]
│   └── Conv2d(10→10, 3x3) + BatchNorm + ReLU + Dropout         [7×7 → 5×5]
├── Output Block
│   ├── Conv2d(10→10, 1x1) + BatchNorm + ReLU                   [5×5 → 5×5]
│   └── AvgPool2d(5×5) [GAP]                                    [5×5 → 1×1]
```

#### Training Configuration
- **Optimizer**: SGD (lr=0.01, momentum=0.9)
- **Epochs**: 20
- **Batch Size**: 128
- **Augmentation**: None
- **Regularization**: BatchNorm + Dropout(0.08)

#### Results
| Epoch | Train Accuracy | Test Accuracy | Test Loss |
|-------|---------------|---------------|-----------|
| 0     | 84.10%        | 96.22%        | 0.1690    |
| 5     | 97.88%        | 98.48%        | 0.0563    |
| 10    | 98.32%        | 98.93%        | 0.0392    |
| 15    | 98.46%        | **99.18%**    | 0.0324    |
| 19    | 98.59%        | **99.16%**    | 0.0318    |

#### Key Improvements
- ✅ **BatchNormalization**: Faster and more stable convergence
- ✅ **Dropout (0.08)**: Reduced overfitting gap (train: 98.59% vs test: 99.16%)
- ✅ **Global Average Pooling (GAP)**: More efficient than large kernel
- ✅ **Better generalization**: Test accuracy improved from 98.66% → 99.18%
- ✅ **Fewer parameters**: 7,110 vs 7,484

#### Key Observations
- Slower initial learning (84.10% @ epoch 0 vs 71.89% in Model 1)
- Better final performance with proper regularization
- Training accuracy lower than test accuracy → good regularization

---

### Model 3: Optimized Architecture with Advanced Training
**File**: `model_3.py` | **Trainer**: `train_2.py`

#### Architecture
```
Total Parameters: 7,798
├── Input Block
│   └── Conv2d(1→10, 3x3) + ReLU + BatchNorm + Dropout(0.1)     [28×28 → 26×26]
├── Convolution Block 1
│   └── Conv2d(10→16, 3x3) + ReLU + BatchNorm + Dropout         [26×26 → 24×24]
├── Transition Block 1
│   ├── Conv2d(16→10, 1x1)                                      [24×24 → 24×24]
│   └── MaxPool2d(2×2)                                          [24×24 → 12×12]
├── Convolution Block 2
│   ├── Conv2d(10→14, 3x3) + ReLU + BatchNorm + Dropout         [12×12 → 10×10]
│   ├── Conv2d(14→14, 3x3) + ReLU + BatchNorm + Dropout         [10×10 → 8×8]
│   ├── Conv2d(14→12, 3x3) + ReLU + BatchNorm + Dropout         [8×8 → 6×6]
│   └── Conv2d(12→12, 3x3, pad=1) + ReLU + BatchNorm + Dropout  [6×6 → 6×6]
├── Output Block
│   ├── AvgPool2d(6×6) [GAP]                                    [6×6 → 1×1]
│   └── Conv2d(12→10, 1x1)                                      [1×1 → 1×1]
```

#### Training Configuration
- **Optimizer**: SGD (lr=0.03, momentum=0.9, weight_decay=1e-4)
- **Epochs**: 20
- **Batch Size**: 128
- **Augmentation**: RandomRotation(-7° to +7°, fill=1)
- **Regularization**: BatchNorm + Dropout(0.1) + Weight Decay

#### Advanced Learning Rate Scheduling
**Two-Stage Strategy:**

1. **Stage 1 (Epochs 0-9): StepLR**
   - Initial LR: 0.03
   - Step size: 5 epochs
   - Gamma: 0.7
   - Purpose: Fast initial convergence

2. **Stage 2 (Epochs 10-19): CosineAnnealingLR**
   - T_max: 10 epochs
   - Eta_min: 5e-5
   - Purpose: Stable fine-tuning with smooth decay

3. **Backup: ReduceLROnPlateau**
   - Factor: 0.5
   - Patience: 3 epochs
   - Min LR: 1e-5
   - Purpose: Emergency adjustment on plateaus

#### Results
| Epoch | Train Accuracy | Test Accuracy | Test Loss | Learning Rate |
|-------|---------------|---------------|-----------|---------------|
| 0     | 90.86%        | 97.77%        | 0.0692    | 0.030000     |
| 4     | 98.32%        | **99.14%**    | 0.0279    | 0.030000     |
| 5     | 98.51%        | **99.26%**    | 0.0238    | 0.021000     |
| 8     | 98.67%        | **99.36%**    | 0.0232    | 0.021000     |
| 10    | 98.80%        | **99.39%**    | 0.0205    | 0.014341     |
| 12    | 98.88%        | **99.41%**    | 0.0208    | 0.011681     |
| 15    | 98.98%        | **99.43%**    | 0.0187    | 0.005111     |
| 17    | 99.03%        | **99.47%**    | 0.0174    | 0.001449     |
| 19    | 99.08%        | **99.48%**    | 0.0172    | 0.000050     |

#### Key Improvements
- ✅ **Data Augmentation**: RandomRotation improves generalization
- ✅ **Higher Initial LR (0.03)**: Faster convergence in early epochs
- ✅ **Two-Stage LR Scheduling**: StepLR → CosineAnnealing for optimal learning
- ✅ **Weight Decay (1e-4)**: Additional L2 regularization
- ✅ **Optimized Architecture**: Better channel distribution (10→16→14→12)
- ✅ **Best Performance**: **99.48% test accuracy** (vs 99.16% in Model 2)
- ✅ **Lower Test Loss**: 0.0172 (vs 0.0318 in Model 2)
- ✅ **Smooth Learning**: Gradual LR decay prevents oscillations

#### Key Observations
- Epoch 4 breakthrough: 99.14% accuracy
- Consistent improvement with LR decay
- Final 10 epochs: fine-tuning with cosine annealing
- Training slower (26-28 it/s) due to RandomRotation augmentation

---

## Training Configurations

### train.py (Used for Model 1 & 2)
```python
# Data Augmentation: None
transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Optimizer
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# No LR scheduling
```

### train_2.py (Used for Model 3)
```python
# Data Augmentation
train_transforms = transforms.Compose([
    transforms.RandomRotation((-7.0, 7.0), fill=(1,)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Optimizer with weight decay
optimizer = optim.SGD(
    model.parameters(), 
    lr=0.03, 
    momentum=0.9, 
    weight_decay=1e-4
)

# Multi-stage LR scheduling
scheduler1 = StepLR(optimizer, step_size=5, gamma=0.7)  # Epochs 0-9
scheduler2 = CosineAnnealingLR(optimizer, T_max=10, eta_min=5e-5)  # Epochs 10-19
backup_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
```

---

## Results Summary

| Model | Parameters | Train Acc | Test Acc | Test Loss | Key Features |
|-------|-----------|-----------|----------|-----------|--------------|
| **Model 1** | 7,484 | 99.33% | 98.66% | 0.0497 | Basic CNN, no regularization |
| **Model 2** | 7,110 | 98.59% | 99.16% | 0.0318 | + BatchNorm, Dropout, GAP |
| **Model 3** | 7,798 | 99.08% | **99.48%** | **0.0172** | + Augmentation, Advanced LR scheduling |

### Performance Progression
- **Model 1 → Model 2**: +0.50% test accuracy (regularization & GAP)
- **Model 2 → Model 3**: +0.32% test accuracy (augmentation & LR scheduling)
- **Overall Improvement**: 98.66% → **99.48%** (+0.82%)

---

## Key Learnings

### 1. **Regularization is Critical**
- Model 1 showed overfitting (99.33% train vs 98.66% test)
- Adding BatchNorm + Dropout reduced the gap and improved generalization

### 2. **Global Average Pooling > Large Kernels**
- GAP (Model 2 & 3) is more parameter-efficient than 7×7 conv (Model 1)
- Provides translation invariance and reduces overfitting

### 3. **Data Augmentation Matters**
- RandomRotation (±7°) in Model 3 significantly improved robustness
- Helps the model generalize to slight variations

### 4. **Learning Rate Scheduling is Powerful**
- Two-stage approach (StepLR → CosineAnnealing) balanced fast convergence with fine-tuning
- Smooth LR decay in final epochs prevented oscillations

### 5. **Architecture Optimization**
- Careful channel distribution (10→16→14→12) balances capacity and efficiency
- Strategic use of 1×1 convolutions for dimension reduction

### 6. **Training Speed Trade-offs**
- Model 1: 36-38 it/s (no augmentation)
- Model 2: 34-36 it/s (dropout overhead)
- Model 3: 26-28 it/s (augmentation overhead)
- **Trade-off**: Slower training for better accuracy

---

## Usage

### Running Model 1
```bash
# Uses model_1.py
python train.py
```

### Running Model 2
```bash
# Change import in train.py to model_2
# from model_2 import Net
python train.py
```

### Running Model 3
```bash
# Uses model_3.py with advanced training
python train_2.py
```

### Requirements
```bash
pip install torch torchvision torchsummary tqdm
```

### Hardware Requirements
- **GPU**: CUDA-capable GPU recommended (T4 or better)
- **Memory**: ~4GB GPU memory
- **Training Time**: 
  - Model 1: ~4 minutes (20 epochs)
  - Model 2: ~4.5 minutes (20 epochs)
  - Model 3: ~5.5 minutes (20 epochs)

---

## Conclusion

This project demonstrates a systematic approach to CNN optimization:
1. Start with a **simple baseline** (Model 1: 98.66%)
2. Add **regularization techniques** (Model 2: 99.16%)
3. Apply **advanced training strategies** (Model 3: 99.48%)

The final model achieves **99.48% test accuracy** with only **7,798 parameters**, demonstrating that efficient architecture design and proper training techniques can achieve excellent results without massive parameter counts.

---

## Author
Assignment 6 - MNIST Classification
