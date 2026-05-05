# Computer-vision-pytorch

A collection of deep learning experiments covering image classification, transfer learning, semantic segmentation, and object detection using PyTorch and torchvision.

---

## Contents

| File | Description | Dataset |
|---|---|---|
| `cifar100_cnn_hyperparameter_study.py` | Vanilla CNN with hyperparameter comparison (optimizer, learning rate, scheduler) | CIFAR-100 |
| `oxford_pets_transfer_learning.py` | Transfer learning with pretrained ResNet-18 for fine-grained classification | Oxford-IIIT Pet |
| `sbd_semantic_segmentation_unet.py` | U-Net architecture for pixel-wise semantic segmentation | Semantic Boundaries Dataset (SBD) |
| `voc2007_object_detection.py` | Mask R-CNN with ResNet-50 FPN backbone for instance-level object detection | PASCAL VOC 2007 |
| `cifar10_cnn_vs_transformer.py` | Comparative benchmark of VGG-11 (CNN) vs ViT-B/16 (Transformer) | CIFAR-10 |

---

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- torchsummary
- numpy
- matplotlib
- scipy

Install dependencies:

```bash
pip install torch torchvision torchsummary numpy matplotlib scipy
```

---

## Usage

Each script is self-contained and downloads its dataset automatically on first run.

```bash
python cifar100_cnn_hyperparameter_study.py
python oxford_pets_transfer_learning.py
python sbd_semantic_segmentation_unet.py
python voc2007_object_detection.py
python cifar10_cnn_vs_transformer.py
```

A CUDA-capable GPU is recommended. All scripts fall back to CPU automatically if no GPU is available.

---

## Experiments Overview

### 1. CIFAR-100 CNN Hyperparameter Study

A 4-layer vanilla CNN (Conv -> MaxPool blocks followed by fully connected layers) trained on CIFAR-100 (100 classes). Experiments vary one hyperparameter at a time:

- **Optimizer:** Adam vs SGD with momentum
- **Learning rate:** 0.001 (baseline) vs 0.01 (high)
- **Scheduler:** StepLR decay (step size 7, gamma 0.1) vs fixed learning rate

### 2. Oxford-IIIT Pet Transfer Learning

Pretrained ResNet-18 (ImageNet weights) fine-tuned for 37-class pet breed classification. Experiments compare different training epoch counts and learning rates with the classification head replaced for the target domain.

### 3. SBD Semantic Segmentation (U-Net)

U-Net implementation trained on the Semantic Boundaries Dataset for 21-class pixel-wise segmentation. Experiments vary learning rate and number of training epochs, evaluated with mean IoU.

### 4. Object Detection (Mask R-CNN)

Mask R-CNN with a ResNet-50 FPN backbone adapted for instance detection. Evaluated on bounding box IoU across different training configurations.

### 5. CNN vs Vision Transformer Benchmark

Side-by-side comparison of:
- **VGG-11** with batch normalization (pretrained, fine-tuned on CIFAR-10)
- **ViT-B/16** (pretrained, fine-tuned on CIFAR-10)

Experiments vary learning rate and number of epochs. Results include training curves, final accuracy, and per-class sample predictions.

---
## Author

Konstantinos Kotsaras

---

## Notes

- All scripts use a fixed random seed (42) for reproducibility.
- Datasets are downloaded automatically to a local `./data` directory on first run.
- Training curves and sample predictions are displayed via matplotlib at the end of each experiment.
