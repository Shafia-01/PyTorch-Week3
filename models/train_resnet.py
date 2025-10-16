import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from resnet18 import resnet18 

# =====================================================================================
# MAIN EXECUTION BLOCK — required for Windows multiprocessing
# =====================================================================================
if __name__ == "__main__":
    print("🚀 Script started successfully")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs("runs/cls", exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Data preparation
    # -------------------------------------------------------------------------
    print("📦 Preparing CIFAR-10 dataset...")

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test)

    print("✅ Dataset loaded successfully!")

    trainloader = DataLoader(trainset, batch_size=64, shuffle=True, num_workers=0)
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=0)

    classes = trainset.classes
    print("✅ DataLoaders initialized!")

    # -------------------------------------------------------------------------
    # 2. Model setup
    # -------------------------------------------------------------------------
    print("🧠 Initializing model...")
    model = resnet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01,
                          momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    print("✅ Model initialized successfully!")

    # -------------------------------------------------------------------------
    # 3. Training and validation
    # -------------------------------------------------------------------------
    def train_one_epoch(epoch):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if (batch_idx + 1) % 100 == 0:
                print(f"  [Batch {batch_idx+1}/{len(trainloader)}] Loss: {loss.item():.4f}")

        train_loss = running_loss / total
        acc = 100. * correct / total
        print(f"Epoch {epoch} | Train Loss: {train_loss:.4f} | Train Acc: {acc:.2f}%")
        return train_loss, acc

    def validate(epoch):
        model.eval()
        loss_total, correct, total = 0.0, 0, 0
        preds_all, labels_all = [], []
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                loss_total += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                preds_all.extend(predicted.cpu().numpy())
                labels_all.extend(targets.cpu().numpy())

        val_loss = loss_total / total
        acc = 100. * correct / total
        print(f"Epoch {epoch} | Val Loss: {val_loss:.4f} | Val Acc: {acc:.2f}%")
        return val_loss, acc, preds_all, labels_all


    # -------------------------------------------------------------------------
    # 4. Training Loop
    # -------------------------------------------------------------------------
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_acc = 0
    num_epochs = 3 

    print("🏋️ Starting training loop...")
    for epoch in range(1, num_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(epoch)
        val_loss, val_acc, preds, labels = validate(epoch)
        scheduler.step()

        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        train_accs.append(tr_acc)
        val_accs.append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "runs/cls/best_resnet18.pth")
            print(f"💾 Saved new best model (Acc: {best_acc:.2f}%)")

    print("✅ Training complete!")

    # -------------------------------------------------------------------------
    # 5. Visualization
    # -------------------------------------------------------------------------
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.xlabel("Epoch")
    plt.legend()
    plt.title("ResNet-18 CIFAR-10 Training Curves")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("runs/cls/curves_cls.png")
    plt.close()

    print("📊 Saved curves at runs/cls/curves_cls.png")

    cm = confusion_matrix(labels, preds, normalize="true")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.title("Normalized Confusion Matrix")
    plt.tight_layout()
    plt.savefig("runs/cls/confusion_matrix.png")
    plt.close()

    print("📈 Saved confusion matrix at runs/cls/confusion_matrix.png")
    print(f"🎯 Best Validation Accuracy: {best_acc:.2f}%")
