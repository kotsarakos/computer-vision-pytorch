import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import vgg11_bn, VGG11_BN_Weights
from torchvision.models import vit_b_16, ViT_B_16_Weights
import matplotlib.pyplot as plt
import numpy as np
import time
import random

# Reproducibility (Seed)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

HYPERPARAMS = {
    'batch_size': 32,
    'learning_rate': 0.0001,
    'num_classes': 10
}

# Dynamic Data Loading
def get_dataloaders(augment=False, resize_size=224, batch_size=32):
    status = "WITH Augmentation" if augment else "WITHOUT Augmentation"
    print(f"\n[Data] Loading CIFAR-10 {status}...")

    # Standard normalization for ImageNet models
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if augment:
        train_transform = transforms.Compose([
            transforms.Resize((resize_size, resize_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            normalize
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((resize_size, resize_size)),
            transforms.ToTensor(),
            normalize
        ])

    # Test transform never has augmentation
    test_transform = transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.ToTensor(),
        normalize
    ])

    train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)

    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    return train_loader, test_loader, classes

# Model Definitions
def get_cnn_model(num_classes=10):
    model = vgg11_bn(weights=VGG11_BN_Weights.DEFAULT)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    return model.to(device)

def get_vit_model(num_classes=10):
    model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model.to(device)

# Training Engine
def evaluate_model(model, loader, criterion):
    model.eval()
    running_loss = 0.0; correct = 0; total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return running_loss / len(loader), 100 * correct / total

def train_classifier(model, train_loader, test_loader, criterion, optimizer, epochs, model_name):
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    model.train()
    start_time = time.time()

    print(f"    -> Training {model_name} for {epochs} epochs...")
    for epoch in range(epochs):
        running_loss = 0.0; correct = 0; total = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        test_loss, test_acc = evaluate_model(model, test_loader, criterion)

        history['train_loss'].append(train_loss); history['test_loss'].append(test_loss)
        history['train_acc'].append(train_acc); history['test_acc'].append(test_acc)


        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%")

    print(f"    -> Finished in {(time.time()-start_time)/60:.2f} mins.")
    return history


# Visualization Functions
def plot_curves(history, title):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train')
    plt.plot(epochs, history['test_loss'], label='Test')
    plt.title(f'{title} Loss'); plt.legend(); plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='Train')
    plt.plot(epochs, history['test_acc'], label='Test')
    plt.title(f'{title} Accuracy'); plt.legend(); plt.grid(True)
    plt.show()

def visualize_samples(model, loader, classes, title="Predictions"):
    model.eval()
    inputs, labels = next(iter(loader))
    inputs, labels = inputs.to(device), labels.to(device)
    outputs = model(inputs)
    _, predicted = torch.max(outputs, 1)

    inputs = inputs.cpu()
    plt.figure(figsize=(12, 6))
    for i in range(min(8, len(inputs))):
        ax = plt.subplot(2, 4, i+1)
        img = inputs[i].permute(1, 2, 0).numpy()
        # Un-normalize for display
        img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
        plt.imshow(np.clip(img, 0, 1))
        color = 'green' if predicted[i] == labels[i] else 'red'
        ax.set_title(f"P: {classes[predicted[i]]}\nT: {classes[labels[i]]}", color=color)
        plt.axis('off')
    plt.suptitle(title); plt.show()


# MAIN EXECUTION
criterion = nn.CrossEntropyLoss()


# EXPERIMENT 1 (Standard Data, 10 Epochs)
print("\n" + "="*60)
print("EXPERIMENT 1: Standard Training (No Augmentation, 10 Epochs)")
print("="*60)

# 1a. Get Data
train_loader_std, test_loader, classes = get_dataloaders(augment=False, batch_size=HYPERPARAMS['batch_size'])

# 1b. Train VGG (Exp 1)
cnn_v1 = get_cnn_model(HYPERPARAMS['num_classes'])
opt_cnn_v1 = optim.Adam(cnn_v1.parameters(), lr=HYPERPARAMS['learning_rate'])
hist_cnn_v1 = train_classifier(cnn_v1, train_loader_std, test_loader, criterion, opt_cnn_v1, 10, "CNN (VGG) - Exp1")
plot_curves(hist_cnn_v1, "Exp1: CNN (VGG)")
visualize_samples(cnn_v1, test_loader, classes, title="CNN Results - Exp1")

# 1c. Train ViT (Exp 1)
vit_v1 = get_vit_model(HYPERPARAMS['num_classes'])
opt_vit_v1 = optim.AdamW(vit_v1.parameters(), lr=HYPERPARAMS['learning_rate'], weight_decay=0.01)
hist_vit_v1 = train_classifier(vit_v1, train_loader_std, test_loader, criterion, opt_vit_v1, 10, "ViT - Exp1")
plot_curves(hist_vit_v1, "Exp1: ViT")
visualize_samples(vit_v1, test_loader, classes, title="ViT Results - Exp1")


# EXPERIMENT 2 (Augmented Data, 5 Epochs)
print("\n" + "="*60)
print("EXPERIMENT 2: Optimized Training (Augmentation, 5 Epochs)")
print("="*60)

# 2a. Get Augmented Data
train_loader_aug, test_loader, classes = get_dataloaders(augment=True, batch_size=HYPERPARAMS['batch_size'])

# 2b. Train VGG (Exp 2)
cnn_v2 = get_cnn_model(HYPERPARAMS['num_classes'])
opt_cnn_v2 = optim.Adam(cnn_v2.parameters(), lr=HYPERPARAMS['learning_rate'])
hist_cnn_v2 = train_classifier(cnn_v2, train_loader_aug, test_loader, criterion, opt_cnn_v2, 5, "CNN (VGG) - Exp2")
plot_curves(hist_cnn_v2, "Exp2: CNN (VGG) + Aug")
visualize_samples(cnn_v2, test_loader, classes, title="CNN Results - Exp2")

# 2c. Train ViT (Exp 2)
vit_v2 = get_vit_model(HYPERPARAMS['num_classes'])
opt_vit_v2 = optim.AdamW(vit_v2.parameters(), lr=HYPERPARAMS['learning_rate'], weight_decay=0.01)
hist_vit_v2 = train_classifier(vit_v2, train_loader_aug, test_loader, criterion, opt_vit_v2, 5, "ViT - Exp2")
plot_curves(hist_vit_v2, "Exp2: ViT + Aug")
visualize_samples(vit_v2, test_loader, classes, title="ViT Results - Exp2")

# FINAL SUMMARY
print("\n" + "="*60)
print("FINAL RESULTS (Experiment 2)")
print("="*60)
print(f"CNN (VGG) Test Acc: {hist_cnn_v2['test_acc'][-1]:.2f}%")
print(f"ViT Test Acc:       {hist_vit_v2['test_acc'][-1]:.2f}%")
print("="*60)
