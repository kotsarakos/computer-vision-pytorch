import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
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

BATCH_SIZE = 32
EPOCHS = 5
NUM_CLASSES = 37

# Data Preprocessing
stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# Data preprocessing and augmentation for training images
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

# Data preprocessing for test images (no augmentation)
transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(*stats)
])

# Load the Oxford-IIIT Pet dataset for image classification
print("Downloading Oxford-IIIT Pet dataset...")
train_dataset = torchvision.datasets.OxfordIIITPet(
    root='./data',
    split='trainval',
    target_types='category',
    download=True,
    transform=transform_train
)

test_dataset = torchvision.datasets.OxfordIIITPet(
    root='./data',
    split='test',
    target_types='category',
    download=True,
    transform=transform_test
)

# Create DataLoaders for batching and shuffling
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
)

test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
)

class_names = train_dataset.classes

# Model Definition (Transfer Learning)
def get_pretrained_model(num_classes):

    # Load ResNet18 with ImageNet weights
    model = resnet18(weights=ResNet18_Weights.DEFAULT)

    # Freeze Backbone (Feature Extractor)
    for param in model.parameters():
        param.requires_grad = False

    # Replace Head (Trainable)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    return model

# Training Function
def train_transfer_learning(model, train_loader, test_loader, criterion, optimizer, epochs):
    
    # Store training and evaluation metrics
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': []
    }

    model.to(device)

    for epoch in range(epochs):

        # Training
        model.train()
        running_train_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()           # Reset gradients
            outputs = model(images)         # Forward pass
            loss = criterion(outputs, labels)
            loss.backward()                 # Backpropagation
            optimizer.step()                # Update model weights

            running_train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (preds == labels).sum().item()

        train_loss = running_train_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train

        # Validation
        model.eval()
        running_test_loss = 0.0
        correct_test = 0
        total_test = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                running_test_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                total_test += labels.size(0)
                correct_test += (preds == labels).sum().item()

        test_loss = running_test_loss / len(test_loader)
        test_acc = 100 * correct_test / total_test

        # Save metrics
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(
            f"Epoch [{epoch+1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%"
        )

    return history


# Plotting Function
def plot_curves(history, title):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(14, 5))

    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['test_loss'], label='Test Loss')
    plt.title(f'{title} - Loss')
    plt.xlabel('Epochs'); plt.ylabel('Loss')
    plt.legend(); plt.grid(True)

    # Accuracy Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='Train Accuracy')
    plt.plot(epochs, history['test_acc'], label='Test Accuracy')
    plt.title(f'{title} - Accuracy')
    plt.xlabel('Epochs'); plt.ylabel('Accuracy (%)')
    plt.legend(); plt.grid(True)

    plt.show()


# Visualization of Predictions
def visualize_predictions(model, test_loader, class_names, num_images=5):
    model.eval()
    images, labels = next(iter(test_loader))

    images = images.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

    images = images.cpu()
    predicted = predicted.cpu()
    labels = labels.cpu()

    # ImageNet stats for un-normalization
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    plt.figure(figsize=(15, 6))
    for i in range(num_images):
        plt.subplot(1, num_images, i+1)

        img = images[i].permute(1, 2, 0).numpy()
        img = img * std + mean
        img = np.clip(img, 0, 1)

        is_correct = predicted[i].item() == labels[i].item()
        color = 'green' if is_correct else 'red'

        pred_name = class_names[predicted[i].item()]
        true_name = class_names[labels[i].item()]

        plt.imshow(img)
        plt.title(f"Pred: {pred_name}\nTrue: {true_name}", color=color, fontsize=9)
        plt.axis('off')
    plt.show()


# MAIN EXPERIMENTS EXECUTION (TRANSFER LEARNING)
criterion = nn.CrossEntropyLoss()


# EXPERIMENT 1: Baseline (LR = 0.001)
print("\n" + "="*50)
print("EXPERIMENT 1: Baseline (LR=0.001)")
print("="*50)

# Initialize Model for Exp 1
print("\n--- Running Exp 1: ResNet18 (LR=0.001) ---")
model_exp1 = get_pretrained_model(NUM_CLASSES).to(device)
optimizer_exp1 = optim.Adam(model_exp1.fc.parameters(), lr=0.001, weight_decay=5e-4)

# Train
history_exp1 = train_transfer_learning(model_exp1, train_loader, test_loader, criterion, optimizer_exp1, EPOCHS)

# Visualize Results
plot_curves(history_exp1, "Exp 1: Baseline (LR=0.001)")
print("Visualizing predictions for Exp 1...")
visualize_predictions(model_exp1, test_loader, class_names)


# EXPERIMENT 2: Low Learning Rate (LR = 0.0001)
print("\n" + "="*50)
print("EXPERIMENT 2: Low Learning Rate (LR=0.0001)")
print("="*50)

# Initialize NEW Model for Exp 2
print("\n--- Running Exp 2: ResNet18 (LR=0.0001) ---")
model_exp2 = get_pretrained_model(NUM_CLASSES).to(device)
optimizer_exp2 = optim.Adam(model_exp2.fc.parameters(), lr=0.0001, weight_decay=5e-4)

# Train
history_exp2 = train_transfer_learning(model_exp2, train_loader, test_loader, criterion, optimizer_exp2, EPOCHS)

# Visualize Results
plot_curves(history_exp2, "Exp 2: Low LR (LR=0.0001)")
print("Visualizing predictions for Exp 2...")
visualize_predictions(model_exp2, test_loader, class_names)


# EXPERIMENT 3: Low LR (LR = 0.0001) + More Epochs (15)
print("\n" + "="*50)
print("EXPERIMENT 3: Low LR (0.0001) + 15 Epochs")
print("="*50)

# 3.1 Initialize NEW Model for Exp 3
print("\n--- Running Exp 3: ResNet18 (LR=0.0001, Epochs=15) ---")
model_exp3 = get_pretrained_model(NUM_CLASSES).to(device)
optimizer_exp3 = optim.Adam(model_exp3.fc.parameters(), lr=0.0001, weight_decay=5e-4)

# 3.2 Train
history_exp3 = train_transfer_learning(model_exp3, train_loader, test_loader, criterion, optimizer_exp3, epochs=15)

# 3.3 Visualize Results
plot_curves(history_exp3, "Exp 3: Low LR (0.0001) + 15 Epochs")
print("Visualizing predictions for Exp 3...")
visualize_predictions(model_exp3, test_loader, class_names)


# EXPERIMENT 4: Fine-Tuning (Unfreezing Last Block)
print("\n" + "="*50)
print("EXPERIMENT 4: Fine-Tuning (Unfreezing Layer 4)")
print("="*50)

# 1. Load Model
print("\n--- Running Exp 4: Fine-Tuning ResNet18 ---")
model_ft = resnet18(weights=ResNet18_Weights.DEFAULT)

# 2. Freeze the early layers (Layer 1, 2, 3 stay frozen)
for param in model_ft.parameters():
    param.requires_grad = False

# 3. UNFREEZE the last convolutional block (Layer 4)
for param in model_ft.layer4.parameters():
    param.requires_grad = True

# 4. Replace Head
num_ftrs = model_ft.fc.in_features
model_ft.fc = nn.Linear(num_ftrs, NUM_CLASSES)
model_ft.to(device)

# 5. Optimizer

optimizer_ft = optim.Adam([
    {'params': model_ft.layer4.parameters(), 'lr': 0.00001},
    {'params': model_ft.fc.parameters(), 'lr': 0.0001}
], weight_decay=5e-4)

# 6. Train
history_ft = train_transfer_learning(model_ft, train_loader, test_loader, criterion, optimizer_ft, epochs=15)

# 7. Visualize
plot_curves(history_ft, "Exp 4: Fine-Tuning (Layer 4 Unfrozen)")
print("Visualizing predictions for Exp 4...")
visualize_predictions(model_ft, test_loader, class_names)
