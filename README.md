<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img src="docs/assets/hero-light.svg" alt="Computer Vision with PyTorch: five deep learning experiments" width="100%">
</picture>

<br><br>

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-models_%26_datasets-EE4C2C)
![CUDA](https://img.shields.io/badge/CUDA-optional-76B900?logo=nvidia&logoColor=white)
![Seed](https://img.shields.io/badge/seed-42-6366F1)

**[Results](#results-at-a-glance)** · **[Experiments](#the-experiments)** · **[Run it](#run-it)** · **[Structure](#project-structure)**

</div>

<br>

A collection of deep learning experiments covering image classification, transfer learning, semantic segmentation and object detection, using PyTorch and torchvision. It was built for the _Computer Vision and Graphics_ course at Harokopio University of Athens (2025–2026).

Each experiment changes **one thing at a time**, such as the optimizer, the learning rate, the loss, the schedule or the augmentation, so every result can be traced to a single cause. The numbers below come from the course report.

## Results at a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-glance-dark.svg">
  <img src="docs/assets/results-glance-light.svg" alt="Best run of each experiment: 51.2% on CIFAR-100, 88.6% on Oxford-IIIT Pet, 19.8% mIoU on SBD, 100% pet detection at IoU 0.5, 94.3% on CIFAR-10" width="100%">
</picture>

## Highlights

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>Five tasks</h3>
      Classification, transfer learning, semantic segmentation, detection and a CNN against Transformer comparison, each in one script.
    </td>
    <td width="33%" valign="top">
      <h3>From scratch and pretrained</h3>
      A CNN and a U-Net trained from zero, next to fine-tuned ResNet-18, Mask R-CNN, VGG-11 and ViT-B/16.
    </td>
    <td width="33%" valign="top">
      <h3>Failures kept in</h3>
      Adam that never converges, a Dice loss that collapses to background, a detector that breaks in its last epoch, each with the reason.
    </td>
  </tr>
</table>

## Contents

| File | Description | Dataset |
|---|---|---|
| [`cifar100_cnn_hyperparameter_study.py`](cifar100_cnn_hyperparameter_study.py) | Vanilla CNN with hyperparameter comparison (optimizer, learning rate, scheduler) | CIFAR-100 |
| [`oxford_pets_transfer_learning.py`](oxford_pets_transfer_learning.py) | Transfer learning with pretrained ResNet-18 for fine-grained classification | Oxford-IIIT Pet |
| [`sbd_semantic_segmentation_unet.py`](sbd_semantic_segmentation_unet.py) | U-Net architecture for pixel-wise semantic segmentation | Semantic Boundaries Dataset (SBD) |
| [`voc2007_object_detection.py`](voc2007_object_detection.py) | Mask R-CNN with ResNet-50 FPN backbone for pet detection, with boxes made from the segmentation masks | Oxford-IIIT Pet |
| [`cifar10_cnn_vs_transformer.py`](cifar10_cnn_vs_transformer.py) | Comparative benchmark of VGG-11 (CNN) vs ViT-B/16 (Transformer) | CIFAR-10 |

## The experiments

### 1. CIFAR-100 CNN Hyperparameter Study

A 4-layer vanilla CNN (Conv → MaxPool blocks followed by fully connected layers) trained on CIFAR-100 (100 classes) for 20 epochs, with random flips and crops. Experiments vary one hyperparameter at a time:

- **Optimizer:** Adam vs SGD with momentum
- **Learning rate:** 0.001 (baseline) vs 0.01 (high)
- **Scheduler:** StepLR decay (step size 7, gamma 0.1) vs fixed learning rate

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cifar100-cnn-dark.svg">
  <img src="docs/assets/cifar100-cnn-light.svg" alt="The vanilla CNN: 3x32x32 input, four conv and pool blocks to 256x2x2, then 1024, 512 and 100 outputs" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-cifar100-dark.svg">
  <img src="docs/assets/results-cifar100-light.svg" alt="CIFAR-100 test accuracy: SGD with StepLR 51.20%, Adam 48.66%, Adam with StepLR 48.24%, SGD at lr 0.01 47.93%, SGD at lr 0.001 21.54%, Adam at lr 0.01 1%" width="100%">
</picture>

<details>
<summary>Training curves of the best run (SGD + StepLR)</summary>
<br>

The accuracy jumps at epochs 7 and 14, exactly where the learning rate drops.

<img src="docs/assets/figures/cifar100-sgd-steplr.webp" alt="Loss and accuracy curves of SGD with StepLR on CIFAR-100, with jumps at epochs 7 and 14" width="70%">

</details>

### 2. Oxford-IIIT Pet Transfer Learning

Pretrained ResNet-18 (ImageNet weights) fine-tuned for 37-class pet breed classification. Experiments compare different training epoch counts and learning rates with the classification head replaced for the target domain. The last run also unfreezes layer 4 with a smaller learning rate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pets-transfer-dark.svg">
  <img src="docs/assets/pets-transfer-light.svg" alt="ResNet-18: experiments 1 to 3 train only the new head, experiment 4 also trains layer 4" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-pets-dark.svg">
  <img src="docs/assets/results-pets-light.svg" alt="Oxford-IIIT Pet test accuracy: fine-tuning 88.61%, 15 epochs at lr 1e-4 85.91%, lr 1e-3 84.98%, lr 1e-4 for 5 epochs 77.81%" width="100%">
</picture>

<details>
<summary>Curves and predictions of the fine-tuned model</summary>
<br>

<img src="docs/assets/figures/pets-finetune.webp" alt="Loss and accuracy curves of the fine-tuned ResNet-18, and five predictions on Abyssinian cats" width="100%">

</details>

### 3. SBD Semantic Segmentation (U-Net)

U-Net implementation trained from scratch on the Semantic Boundaries Dataset for 21-class pixel-wise segmentation. Background pixels get a weight of 0.1 in the cross-entropy loss. Experiments vary the learning rate, the number of epochs, the loss (weighted cross-entropy or Dice) and the schedule, evaluated with mean IoU without the background.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sbd-unet-dark.svg">
  <img src="docs/assets/sbd-unet-light.svg" alt="U-Net: encoder 64 to 512 channels, bottleneck 1024, mirrored decoder with skip connections, 21 classes per pixel" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-sbd-dark.svg">
  <img src="docs/assets/results-sbd-light.svg" alt="SBD: StepLR run 19.75% mIoU and 72.40% pixel accuracy; Dice loss 0% mIoU with 70.04% pixel accuracy" width="100%">
</picture>

<details>
<summary>Predictions of the best run, and of the Dice run that collapsed</summary>
<br>

<table>
  <tr>
    <td width="50%" align="center"><b>Weighted CE + StepLR</b><br><img src="docs/assets/figures/sbd-steplr-predictions.webp" alt="U-Net predictions after 25 epochs with StepLR" width="100%"></td>
    <td width="50%" align="center"><b>Dice loss</b>: predicts only background<br><img src="docs/assets/figures/sbd-dice-collapse.webp" alt="U-Net with Dice loss predicts background everywhere" width="100%"></td>
  </tr>
</table>

</details>

### 4. Object Detection (Mask R-CNN)

Mask R-CNN with a ResNet-50 FPN backbone and COCO weights, adapted to two classes: background and pet. The Oxford-IIIT Pet dataset has no box labels, so each box is made from the pet pixels of the segmentation trimap. A validation image counts as detected when the best predicted box has an IoU of at least 0.5 with the true box. Experiments compare SGD, Adam and random horizontal flips.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pets-detection-dark.svg">
  <img src="docs/assets/pets-detection-light.svg" alt="From trimap to pet pixels to a box, then Mask R-CNN, scored at IoU 0.5" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-detection-dark.svg">
  <img src="docs/assets/results-detection-light.svg" alt="Pet detection accuracy: SGD 100%, SGD with flips 99.86%, Adam 0% after collapsing in epoch 5" width="100%">
</picture>

<details>
<summary>Detections with SGD, and the Adam model after it broke</summary>
<br>

<table>
  <tr>
    <td width="50%" align="center"><b>SGD + flips</b>: green is the true box, red the prediction<br><img src="docs/assets/figures/detection-sgd-flips.webp" alt="Two dogs detected with predicted boxes on top of the true boxes" width="100%"></td>
    <td width="50%" align="center"><b>Adam, epoch 5</b>: no detections left<br><img src="docs/assets/figures/detection-adam-collapse.webp" alt="Two dogs with only the true box and no detection" width="100%"></td>
  </tr>
</table>

</details>

### 5. CNN vs Vision Transformer Benchmark

Side-by-side comparison of:
- **VGG-11** with batch normalization (pretrained, fine-tuned on CIFAR-10)
- **ViT-B/16** (pretrained, fine-tuned on CIFAR-10)

Images are resized to 224×224. Experiment 1 trains for 10 epochs without augmentation, experiment 2 for 5 epochs with flips and rotations. Results include training curves, final accuracy, and per-class sample predictions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cifar10-cnn-vs-vit-dark.svg">
  <img src="docs/assets/cifar10-cnn-vs-vit-light.svg" alt="VGG-11-BN reads the image with conv layers, ViT-B/16 cuts it into 196 patches for a 12-layer Transformer" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-cifar10-dark.svg">
  <img src="docs/assets/results-cifar10-light.svg" alt="CIFAR-10: ViT 94.03% and 94.34%, VGG 92.40% and 91.96%" width="100%">
</picture>

<details>
<summary>ViT curves and predictions (experiment 2)</summary>
<br>

<img src="docs/assets/figures/cifar10-vit-curves.webp" alt="ViT loss and accuracy curves over 5 epochs with augmentation" width="80%">

<img src="docs/assets/figures/cifar10-vit-predictions.webp" alt="Eight CIFAR-10 test images, all predicted correctly by ViT" width="80%">

</details>

## Run it

### Requirements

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

### Usage

Each script is self-contained and downloads its dataset automatically on first run.

```bash
python cifar100_cnn_hyperparameter_study.py
python oxford_pets_transfer_learning.py
python sbd_semantic_segmentation_unet.py
python voc2007_object_detection.py
python cifar10_cnn_vs_transformer.py
```

> [!TIP]
> A CUDA-capable GPU is recommended. All scripts fall back to CPU automatically if no GPU is available.

### Notes

- All scripts use a fixed random seed (42) for reproducibility.
- Datasets are downloaded automatically to a local `./data` directory on first run.
- Training curves and sample predictions are displayed via matplotlib at the end of each experiment.

## Project structure

```
cifar100_cnn_hyperparameter_study.py   # 1. vanilla CNN, optimizers, learning rates, StepLR
oxford_pets_transfer_learning.py       # 2. ResNet-18 feature extraction and fine-tuning
sbd_semantic_segmentation_unet.py      # 3. U-Net, weighted cross-entropy, Dice loss, StepLR
voc2007_object_detection.py            # 4. Mask R-CNN on Oxford-IIIT Pet
cifar10_cnn_vs_transformer.py          # 5. VGG-11-BN vs ViT-B/16
docs/assets/                           # README diagrams, result charts and report figures
```

## Datasets and credits

- [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html), Krizhevsky, 2009
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), Parkhi et al., 2012
- [Semantic Boundaries Dataset](http://home.bharathh.info/pubs/codes/SBD/download.html), Hariharan et al., 2011
- Pretrained weights from [torchvision](https://pytorch.org/vision/stable/models.html): ResNet-18, VGG-11-BN and ViT-B/16 on ImageNet, Mask R-CNN on COCO

## Author

Konstantinos Kotsaras

<div align="center">
<br>
<sub>Built by <a href="https://kotsaras.dev">Konstantinos Kotsaras</a></sub>
</div>
