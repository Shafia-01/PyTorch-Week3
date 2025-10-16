"""
preds_grid.py
Generate correct and misclassified prediction grids for trained ResNet-18 on CIFAR-10.
Outputs: runs/cls/preds_grid.png, runs/cls/miscls_grid.png
"""

import os
import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from resnet18 import resnet18

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("runs/cls", exist_ok=True)

    # same normalization as training
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    testset = torchvision.datasets.CIFAR10(root="./data", train=False,
                                           download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=0)
    classes = testset.classes

    # Load trained model
    model = resnet18(num_classes=10)
    model.load_state_dict(torch.load("runs/cls/best_resnet18.pth", map_location=device))
    model.to(device)
    model.eval()
    print("✅ Model loaded for grid visualization")

    # collect some predictions
    all_images, all_labels, all_preds = [], [], []
    with torch.no_grad():
        for images, labels in testloader:
            outputs = model(images.to(device))
            _, preds = torch.max(outputs, 1)
            all_images.append(images)
            all_labels.append(labels)
            all_preds.append(preds.cpu())
    images = torch.cat(all_images)
    labels = torch.cat(all_labels)
    preds = torch.cat(all_preds)

    correct_idx = (preds == labels)
    wrong_idx = (preds != labels)

    def imshow(img):
        img = img / 2 + 0.5  # unnormalize
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))

    def save_grid(indices, fname, title):
        idxs = torch.where(indices)[0][:25]  # first 25 samples
        grid = torchvision.utils.make_grid(images[idxs])
        plt.figure(figsize=(6, 6))
        imshow(grid)
        plt.axis("off")
        plt.title(title)
        plt.savefig(f"runs/cls/{fname}")
        plt.close()

    save_grid(correct_idx, "preds_grid.png", "Correct Predictions")
    save_grid(wrong_idx, "miscls_grid.png", "Misclassified Predictions")

    print("🖼️ Saved grids:")
    print("   runs/cls/preds_grid.png")
    print("   runs/cls/miscls_grid.png")
