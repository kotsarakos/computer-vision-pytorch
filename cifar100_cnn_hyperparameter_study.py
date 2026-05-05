import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.optim as optim
import matplotlib.pyplot as plt
import time
from torchsummary import summary
import numpy as np
from torch.optim.lr_scheduler import StepLR
from torchsummary import summary


# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

# Data preprocessing for CIFAR-100
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5071, 0.4867, 0.4408],
        std=[0.2675, 0.2565, 0.2761]
    )
])

# Convert images to tensors and apply normalization
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5071, 0.4867, 0.4408],
        std=[0.2675, 0.2565, 0.2761]
    )
])

# Load CIFAR-100 training dataset with data augmentation
train_dataset = datasets.CIFAR100(
    root="./data",
    train=True,
    download=True,
    transform=transform_train
)

# Load CIFAR-100 test dataset with preprocessing only
test_dataset = datasets.CIFAR100(
    root="./data",
    train=False,
    download=True,
    transform=transform_test
)

# Create DataLoaders to handle batching and shuffling
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)


# Vanilla CNN model definition
class VanillaCNN(nn.Module):
    """
    A simple vanilla CNN with 4 convolutional layers.
    Backbone consists only of convolution and pooling layers.
    """

    def __init__(self, num_classes=100):
        super(VanillaCNN, self).__init__()

        # Convolutional Backbone
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Classification Head
        self.fc1 = nn.Linear(256 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        # Conv Block 1
        x = F.relu(self.conv1(x))
        x = self.pool(x)  # 32x32 -> 16x16

        # Conv Block 2
        x = F.relu(self.conv2(x))
        x = self.pool(x)  # 16x16 -> 8x8

        # Conv Block 3
        x = F.relu(self.conv3(x))
        x = self.pool(x)  # 8x8 -> 4x4

        # Conv Block 4
        x = F.relu(self.conv4(x))
        x = self.pool(x)  # 4x4 -> 2x2

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x

# Model initialization
model = VanillaCNN(num_classes=100).to(device)

print("--- Architecture Summary for Requirement A ---")
summary(model, (3, 32, 32)) # (Channels, Height, Width)

# Sanity check
dummy_input = torch.randn(1, 3, 32, 32).to(device)
dummy_output = model(dummy_input)
print("Output shape:", dummy_output.shape)


# Enhanced Training Function with Metrics Tracking
def train_with_metrics(model, train_loader, test_loader, criterion, optimizer, epochs=10):
    """
    Trains the model and tracks Train Loss, Test Loss, and Test Accuracy.
    """
    history = {
        'train_loss': [],
        'test_loss': [],
        'test_acc': []
    }

    model.to(device)

    for epoch in range(epochs):
        # Training Phase
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        # Evaluation Phase
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                # Calculate Validation Loss
                loss = criterion(outputs, labels)
                test_loss += loss.item()

                # Calculate Accuracy
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_test_loss = test_loss / len(test_loader)
        acc = 100 * correct / total

        history['test_loss'].append(avg_test_loss)
        history['test_acc'].append(acc)

        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f} | Acc: {acc:.2f}%")

    return history

def train_with_scheduler(model, train_loader, test_loader, criterion, optimizer, scheduler, epochs=20):
    history = {'train_loss': [], 'test_loss': [], 'test_acc': []}
    model.to(device)

    for epoch in range(epochs):
        # Training
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # UPDATE LR
        scheduler.step()

        avg_train_loss = running_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        # Evaluation
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_test_loss = test_loss / len(test_loader)
        acc = 100 * correct / total
        history['test_loss'].append(avg_test_loss)
        history['test_acc'].append(acc)

        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch [{epoch+1}/{epochs}] | LR: {current_lr:.5f} | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f} | Acc: {acc:.2f}%")

    return history


# Plotting Function for Visualizing Results
def plot_curves(history, experiment_name):
    """
    Plots Training Loss vs Test Loss and Test Accuracy curves.
    """
    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(12, 5))

    # Plot Loss (Train vs Test)
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'r-o', label='Training Loss')
    plt.plot(epochs, history['test_loss'], 'g-o', label='Test (Val) Loss')
    plt.title(f'Loss Curve: {experiment_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['test_acc'], 'b-o', label='Test Accuracy')
    plt.title(f'Accuracy Curve: {experiment_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

# Running Experiments
def visualize_results(model, test_loader, num_images=5):
    model.eval()
    images, labels = next(iter(test_loader))
    outputs = model(images.to(device))
    _, predicted = torch.max(outputs, 1)

    classes = test_dataset.classes

    # Define mean and std for CIFAR-100 normalization reversal
    mean = np.array([0.5071, 0.4867, 0.4408])
    std = np.array([0.2675, 0.2565, 0.2761])

    plt.figure(figsize=(15, 4))
    for i in range(num_images):
        plt.subplot(1, num_images, i+1)

        # 1. Get image and move channels to the end (H, W, C)
        img = images[i].permute(1, 2, 0).cpu().numpy()

        # 2. Reverse the normalization: img = (normalized_img * std) + mean
        img = img * std + mean

        # 3. Clip values to stay within [0, 1] range for imshow
        img = np.clip(img, 0, 1)

        plt.imshow(img)
        color = 'green' if predicted[i] == labels[i] else 'red'
        plt.title(f"Pred: {classes[predicted[i]]}\nActual: {classes[labels[i]]}", color=color)
        plt.axis('off')
    plt.show()


# MAIN EXPERIMENTS EXECUTION
EPOCHS = 20
BASE_LR = 0.001
criterion = nn.CrossEntropyLoss()

#EXPERIMENT 1: Baseline (LR = 0.001)
print("\n" + "="*50)
print("EXPERIMENT 1: Baseline (LR=0.001)")
print("="*50)

# 1.1 Adam Baseline
print("\n--- Running Exp 1.1: Adam (LR=0.001) ---")
model_adam = VanillaCNN(num_classes=100).to(device)
optimizer_adam = torch.optim.Adam(model_adam.parameters(), lr=BASE_LR)
history_adam = train_with_metrics(model_adam, train_loader, test_loader, criterion, optimizer_adam, EPOCHS)
plot_curves(history_adam, f"Exp 1: Adam (LR={BASE_LR})")
visualize_results(model_adam, test_loader)

# 1.2 SGD Baseline
print("\n--- Running Exp 1.2: SGD (LR=0.001) ---")
model_sgd = VanillaCNN(num_classes=100).to(device)
optimizer_sgd = torch.optim.SGD(model_sgd.parameters(), lr=BASE_LR, momentum=0.9, weight_decay=5e-4)
history_sgd = train_with_metrics(model_sgd, train_loader, test_loader, criterion, optimizer_sgd, EPOCHS)
plot_curves(history_sgd, f"Exp 1: SGD (LR={BASE_LR})")
visualize_results(model_sgd, test_loader)


# EXPERIMENT 2: High Learning Rate (LR = 0.01)
print("\n" + "="*50)
print("EXPERIMENT 2: High Learning Rate (LR=0.01)")
print("="*50)

# 2.1 Adam High LR
print("\n--- Running Exp 2.1: Adam (LR=0.01) ---")
model_adam_high = VanillaCNN(num_classes=100).to(device)
optimizer_adam_high = torch.optim.Adam(model_adam_high.parameters(), lr=0.01)
history_adam_high = train_with_metrics(model_adam_high, train_loader, test_loader, criterion, optimizer_adam_high, EPOCHS)
plot_curves(history_adam_high, "Exp 2: Adam (LR=0.01)")
visualize_results(model_adam_high, test_loader)

# 2.2 SGD High LR
print("\n--- Running Exp 2.2: SGD (LR=0.01) ---")
model_sgd_high = VanillaCNN(num_classes=100).to(device)
optimizer_sgd_high = torch.optim.SGD(model_sgd_high.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
history_sgd_high = train_with_metrics(model_sgd_high, train_loader, test_loader, criterion, optimizer_sgd_high, EPOCHS)
plot_curves(history_sgd_high, "Exp 2: SGD (LR=0.01)")
visualize_results(model_sgd_high, test_loader)


# EXPERIMENT 3: Schedulers (Dynamic LR)
print("\n" + "="*50)
print("EXPERIMENT 3: Schedulers (Dynamic LR)")
print("="*50)

# 3.1 Adam + Scheduler
print("\n--- Running Exp 3.1: Adam + Scheduler ---")
model_adam_sched = VanillaCNN(num_classes=100).to(device)
optimizer_adam_sched = torch.optim.Adam(model_adam_sched.parameters(), lr=0.001)
scheduler_adam = StepLR(optimizer_adam_sched, step_size=7, gamma=0.1)

history_adam_sched = train_with_scheduler(model_adam_sched, train_loader, test_loader, criterion, optimizer_adam_sched, scheduler_adam, EPOCHS)
plot_curves(history_adam_sched, "Exp 3: Adam + Scheduler")
visualize_results(model_adam_sched, test_loader)

# 3.2 SGD + Scheduler
print("\n--- Running Exp 3.2: SGD + Scheduler ---")
model_sgd_sched = VanillaCNN(num_classes=100).to(device)
optimizer_sgd_sched = torch.optim.SGD(model_sgd_sched.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler_sgd = StepLR(optimizer_sgd_sched, step_size=7, gamma=0.1)

history_sgd_sched = train_with_scheduler(model_sgd_sched, train_loader, test_loader, criterion, optimizer_sgd_sched, scheduler_sgd, EPOCHS)
plot_curves(history_sgd_sched, "Exp 3: SGD + Scheduler")
visualize_results(model_sgd_sched, test_loader)

