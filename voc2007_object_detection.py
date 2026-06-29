import torch
import torchvision
import numpy as np
import random
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision.transforms import functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import box_iou

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Dataset
class OxfordPetDetection(torchvision.datasets.OxfordIIITPet):
    def __init__(self, *args, augment=False, **kwargs):
        super().__init__(*args, target_types="segmentation", **kwargs)
        self.augment = augment

    def __getitem__(self, idx):
        img, mask = super().__getitem__(idx)
        mask = np.array(mask)

        # 1: Pet, 2: Background, 3: Border. Keep only Pet.
        binary_mask = (mask == 1).astype(np.uint8)

        # Handle cases with no object
        if np.sum(binary_mask) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, binary_mask.shape[0], binary_mask.shape[1]), dtype=torch.uint8)
        else:
            ys, xs = np.where(binary_mask)
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()

            # Avoid 0-area boxes
            if x_max <= x_min: x_max = x_min + 1
            if y_max <= y_min: y_max = y_min + 1

            boxes = torch.tensor([[x_min, y_min, x_max, y_max]], dtype=torch.float32)
            labels = torch.ones((1,), dtype=torch.int64)
            masks = torch.tensor(binary_mask, dtype=torch.uint8).unsqueeze(0)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks
        }

        if self.augment and random.random() > 0.5:
            img = F.hflip(img)
            w = img.width
            if len(boxes) > 0:
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                masks = torch.flip(masks, dims=[2])
                target["boxes"] = boxes
                target["masks"] = masks

        img = F.to_tensor(img)
        return img, target

def collate_fn(batch):
    return tuple(zip(*batch))


# Model
def get_model():
    model = maskrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, 2)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, 2)

    return model.to(device)

# Train / Evaluate
def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0.0
    for imgs, targets in loader:
        imgs = [img.to(device) for img in imgs]
        # Move targets (dictionaries containing 'boxes', 'labels', etc.)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(imgs, targets)

        # Sum up all individual losses to get the final scalar for backprop
        loss = sum(loss_dict.values())

        # Standard optimization step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = [img.to(device) for img in imgs]
            outputs = model(imgs)

            for out, tgt in zip(outputs, targets):
                if len(tgt["boxes"]) > 0: # Only count if there is a ground truth object
                    total += 1
                    if len(out["boxes"]) > 0:
                        iou = box_iou(out["boxes"].cpu(), tgt["boxes"])
                        if iou.max() >= 0.5:
                            correct += 1

    return 100.0 * correct / total if total > 0 else 0.0


# Plotting & Visualization
def plot_curves(history, title):
    epochs = range(1, len(history["loss"]) + 1)
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["loss"], 'b-o')
    plt.title(f"{title} - Loss")
    plt.xlabel("Epochs")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["acc"], 'g-o')
    plt.title(f"{title} - Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("%")
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def visualize_predictions(model, dataset, num_samples=3, score_thr=0.5):
    model.eval()
    idxs = random.sample(range(len(dataset)), num_samples)

    plt.figure(figsize=(12, 4 * num_samples))

    for i, idx in enumerate(idxs):
        img, target = dataset[idx]
        img_in = img.unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_in)[0]

        img_np = img.permute(1, 2, 0).cpu().numpy()

        # Ground Truth Box (Green)
        gt_boxes = target["boxes"].numpy()

        plt.subplot(num_samples, 1, i + 1)
        plt.imshow(img_np)
        ax = plt.gca()

        for box in gt_boxes:
            x1, y1, x2, y2 = box
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       fill=False, edgecolor='green', linewidth=2, label='Ground Truth'))

        # Predicted Box (Red)
        if len(output["boxes"]) > 0:
            scores = output["scores"].cpu().numpy()
            keep = scores >= score_thr
            if keep.any():
                pred_box = output["boxes"][keep][0].cpu().numpy() # Top-1 prediction
                score = scores[keep][0]
                px1, py1, px2, py2 = pred_box
                ax.add_patch(plt.Rectangle((px1, py1), px2 - px1, py2 - py1,
                                           fill=False, edgecolor='red', linewidth=2, label='Prediction'))
                plt.title(f"Score: {score:.2f}")
            else:
                plt.title("No detection > threshold")
        else:
             plt.title("No detection")

        plt.axis("off")
        if i == 0: plt.legend()

    plt.tight_layout()
    plt.show()

# Experiment Runner
def run_experiment(title, optimizer_type="SGD", augment=False, lr=1e-3, epochs=5):
    print(f"\n{'='*60}\n{title}\n{'='*60}")

    dataset = OxfordPetDetection(root="./data", split="trainval", download=True, augment=augment)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False, collate_fn=collate_fn)

    model = get_model()
    params = [p for p in model.parameters() if p.requires_grad]

    if optimizer_type == "SGD":
        optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    else:
        optimizer = torch.optim.Adam(params, lr=lr)

    history = {"loss": [], "acc": []}

    for epoch in range(epochs):
        loss = train_one_epoch(model, train_loader, optimizer)
        acc = evaluate(model, val_loader)

        history["loss"].append(loss)
        history["acc"].append(acc)
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {loss:.4f} | Val Acc: {acc:.2f}%")

    # 1. Plot Curves
    plot_curves(history, title)

    # 2. Visualize Predictions
    visualize_predictions(model, val_set, num_samples=3)


# RUN EXPERIMENTS
if __name__ == "__main__":
    # 1. Baseline
    run_experiment("Exp 1: Baseline (SGD)", optimizer_type="SGD", augment=False, epochs=5)

    # 2. Optimizer Adam
    run_experiment("Exp 2: Adam Optimizer", optimizer_type="Adam", augment=False, epochs=5)

    # 3. Data Augmentation
    run_experiment("Exp 3: With Augmentation", optimizer_type="SGD", augment=True, epochs=5)
