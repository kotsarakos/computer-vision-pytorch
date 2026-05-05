pip install scipy

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import random

# Reproducibility (Seed)
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Configuration & Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Global Hyperparameters
BATCH_SIZE = 8
IMG_HEIGHT = 256
IMG_WIDTH = 256
NUM_CLASSES = 21

# Dataset & DataLoader (SBD)
class SBDTransform:
    def __init__(self, height, width):
        self.height = height
        self.width = width

    def __call__(self, image, target):
        # Resize
        image = TF.resize(image, (self.height, self.width))
        target = TF.resize(target, (self.height, self.width), interpolation=torchvision.transforms.InterpolationMode.NEAREST)

        # Normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        # Target to Long
        target = torch.as_tensor(np.array(target), dtype=torch.long)
        return image, target

print("Loading SBD Dataset...")
try:
    dataset = torchvision.datasets.SBDataset(
        root='./data',
        image_set='train',
        mode='segmentation',
        download=True,
        transforms=SBDTransform(IMG_HEIGHT, IMG_WIDTH)
    )

    # Split Train/Val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=8)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=8)
    print("Dataset loaded successfully.")

except Exception as e:
    print(f"Error loading SBD: {e}")

# U-Net Architecture
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        features = [64, 128, 256, 512]
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1]*2)

        # Decoder
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature*2, feature))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx//2]
            if x.shape != skip_connection.shape:
                x = TF.resize(x, size=skip_connection.shape[2:])
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](concat_skip)
        return self.final_conv(x)

# Custom Dice Loss
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        targets_one_hot = torch.nn.functional.one_hot(targets, num_classes=NUM_CLASSES).permute(0, 3, 1, 2).float()

        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))

        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)

        # Ignore Background (Class 0)
        dice_score_objects = dice_score[:, 1:]
        return 1 - dice_score_objects.mean()


# Evaluation & Training Functions
def evaluate_model(loader, model, criterion, device="cuda"):
    model.eval()
    running_loss = 0.0
    num_correct = 0
    num_pixels = 0
    intersection_sum = torch.zeros(NUM_CLASSES).to(device)
    union_sum = torch.zeros(NUM_CLASSES).to(device)

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            preds_raw = model(x)
            loss = criterion(preds_raw, y)
            running_loss += loss.item()

            preds = torch.argmax(preds_raw, dim=1)

            # Pixel Accuracy
            num_correct += (preds == y).sum().item()
            num_pixels += torch.numel(preds)

            # mIoU calculation
            for cls in range(NUM_CLASSES):
                pred_mask = (preds == cls)
                true_mask = (y == cls)
                intersection = (pred_mask & true_mask).sum().float()
                union = (pred_mask | true_mask).sum().float()
                intersection_sum[cls] += intersection
                union_sum[cls] += union

    avg_loss = running_loss / len(loader)
    pixel_acc = (num_correct / num_pixels) * 100

    epsilon = 1e-6
    iou_per_class = intersection_sum / (union_sum + epsilon)
    # Ignore Background (Class 0)
    miou = iou_per_class[1:].mean().item() * 100

    model.train()
    return avg_loss, pixel_acc, miou

def train_segmentation(model, loader, val_loader, optimizer, criterion, epochs, scheduler=None):
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': [], 'test_miou': []
    }

    model.train()

    for epoch in range(epochs):
        running_train_loss = 0.0
        train_correct = 0
        train_pixels = 0

        for data, targets in loader:

            # Move inputs and targets to the configured device (GPU/CPU)
            data = data.to(device)
            targets = targets.to(device)

            # Forward pass: Compute model predictions
            predictions = model(data)
            loss = criterion(predictions, targets)

            # Backward pass: Compute gradients and update weights
            optimizer.zero_grad()  # Clear previous gradients
            loss.backward()        # Backpropagation
            optimizer.step()       # Update parameters

            # Track training metrics
            running_train_loss += loss.item()

            # Get class predictions (argmax across channel dimension)
            preds = torch.argmax(predictions, dim=1)
            train_correct += (preds == targets).sum().item()
            train_pixels += torch.numel(preds)

        # SCHEDULER STEP
        if scheduler is not None:
            scheduler.step()

        train_loss = running_train_loss / len(loader)
        train_acc = (train_correct / train_pixels) * 100

        test_loss, test_acc, test_miou = evaluate_model(val_loader, model, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['test_miou'].append(test_miou)

        lr_info = f" | LR: {optimizer.param_groups[0]['lr']:.1e}" if scheduler else ""

        print(
            f"Epoch [{epoch+1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%, mIoU: {test_miou:.2f}%"
            f"{lr_info}"
        )

    return history

def plot_curves(history, title):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(14, 5))

    def to_cpu_list(data):
        return [x.item() if torch.is_tensor(x) else x for x in data]

    plt.subplot(1, 2, 1)
    plt.plot(epochs, to_cpu_list(history['train_loss']), label='Train Loss')
    plt.plot(epochs, to_cpu_list(history['test_loss']), label='Test Loss')
    plt.title(f'{title} - Loss')
    plt.xlabel('Epochs'); plt.ylabel('Loss')
    plt.legend(); plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, to_cpu_list(history['train_acc']), label='Train Acc', linestyle='--')
    plt.plot(epochs, to_cpu_list(history['test_acc']), label='Test Acc')
    plt.plot(epochs, to_cpu_list(history['test_miou']), label='Test mIoU (No BG)')
    plt.title(f'{title} - Metrics')
    plt.xlabel('Epochs'); plt.ylabel('Score (%)')
    plt.legend(); plt.grid(True)

    plt.tight_layout(); plt.show()

def visualize_predictions(model, loader, num_samples=3):
    model.eval()

    # Get a single batch of data
    x, y = next(iter(loader))
    x = x.to(device)

    # Perform inference without calculating gradients
    with torch.no_grad():
        preds = torch.argmax(model(x), dim=1)

    plt.figure(figsize=(10, num_samples * 3))
    for i in range(num_samples):

        # Prepare image: move to CPU, change format to (H, W, C) for plotting
        img = x[i].cpu().permute(1, 2, 0).numpy()
        img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)
        truth = y[i].cpu().numpy()
        prediction = preds[i].cpu().numpy()

        plt.subplot(num_samples, 3, i*3 + 1); plt.imshow(img); plt.title("Image"); plt.axis("off")
        plt.subplot(num_samples, 3, i*3 + 2); plt.imshow(truth, cmap='jet'); plt.title("Ground Truth"); plt.axis("off")
        plt.subplot(num_samples, 3, i*3 + 3); plt.imshow(prediction, cmap='jet'); plt.title("Prediction"); plt.axis("off")
    plt.tight_layout(); plt.show()


# MAIN EXPERIMENTS EXECUTION

# 1. Define Loss Functions
weights_ce = torch.ones(NUM_CLASSES)
weights_ce[0] = 0.1 # Penalty for BG
weights_ce = weights_ce.to(device)
criterion_ce = nn.CrossEntropyLoss(weight=weights_ce)

criterion_dice = DiceLoss()


# EXPERIMENT 1: Baseline (LR=0.001, 10 Epochs)
print("\n" + "="*50)
print("EXPERIMENT 1: Baseline (LR=0.001, CE Loss)")
print("="*50)

model_exp1 = UNet(in_channels=3, out_channels=NUM_CLASSES).to(device)
optimizer_exp1 = optim.Adam(model_exp1.parameters(), lr=0.001)
history_exp1 = train_segmentation(model_exp1, train_loader, val_loader, optimizer_exp1, criterion_ce, epochs=10)

plot_curves(history_exp1, "Exp 1: Baseline")
visualize_predictions(model_exp1, val_loader)

# EXPERIMENT 2: Sensitivity (LR=0.0001, 10 Epochs)
print("\n" + "="*50)
print("EXPERIMENT 2: Low LR (LR=0.0001, CE Loss)")
print("="*50)

model_exp2 = UNet(in_channels=3, out_channels=NUM_CLASSES).to(device)
optimizer_exp2 = optim.Adam(model_exp2.parameters(), lr=0.0001)
history_exp2 = train_segmentation(model_exp2, train_loader, val_loader, optimizer_exp2, criterion_ce, epochs=10)

plot_curves(history_exp2, "Exp 2: Low LR")
visualize_predictions(model_exp2, val_loader)

# EXPERIMENT 3: Optimization A - Dice Loss
print("\n" + "="*50)
print("EXPERIMENT 3: Dice Loss (LR=0.001, 10 Epochs)")
print("="*50)

model_exp3 = UNet(in_channels=3, out_channels=NUM_CLASSES).to(device)
optimizer_exp3 = optim.Adam(model_exp3.parameters(), lr=0.001)
history_exp3 = train_segmentation(model_exp3, train_loader, val_loader, optimizer_exp3, criterion_dice, epochs=10)

plot_curves(history_exp3, "Exp 3: Dice Loss (Collapse)")
visualize_predictions(model_exp3, val_loader)

# EXPERIMENT 4: The  Scheduler (Start Low + Fine Tune)
print("\n" + "="*50)
print("EXPERIMENT 4: Scheduler (Start 1e-4 -> 1e-5)")
print("="*50)

# 1. Initialize Model
model_exp4 = UNet(in_channels=3, out_channels=NUM_CLASSES).to(device)

# 2. Optimizer
optimizer_exp4 = optim.Adam(model_exp4.parameters(), lr=0.0001)

# 3. Scheduler
scheduler = optim.lr_scheduler.StepLR(optimizer_exp4, step_size=15, gamma=0.1)

# 4. Train for 25 Epochs (More time for convergence)
history_exp4 = train_segmentation(
    model_exp4,
    train_loader,
    val_loader,
    optimizer_exp4,
    criterion_ce,
    epochs=25,
    scheduler=scheduler
)

plot_curves(history_exp4, "Exp 4: Optimal Schedule")
print("Visualizing Exp 4...")
visualize_predictions(model_exp4, val_loader)
