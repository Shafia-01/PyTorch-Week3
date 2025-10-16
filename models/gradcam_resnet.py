"""
gradcam_resnet.py
Generate Grad-CAM heatmaps for trained ResNet-18 on CIFAR-10.
Outputs: runs/cls/gradcam_<classname>.png
"""

import os
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import cv2
from resnet18 import resnet18   # adjust if using package path

# --------------------------------------------------------------
# Grad-CAM Implementation
# --------------------------------------------------------------
class GradCAM:
    def __init__(self, model, target_layer_name):
        self.model = model
        self.model.eval()
        # find the target layer (e.g., layer4)
        self.target_layer = dict([*model.named_modules()])[target_layer_name]
        self.gradients = None
        self.activations = None

        # forward and backward hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # backward for target class
        self.model.zero_grad()
        score = output[0, target_class]
        score.backward()

        gradients = self.gradients[0]          # [C, H, W]
        activations = self.activations[0]      # [C, H, W]
        weights = gradients.mean(dim=(1, 2))   # channel-wise weights

        # weighted sum of activations
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU & normalize
        cam = torch.relu(cam)
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)
        return cam.cpu().numpy()


# --------------------------------------------------------------
# Main Execution
# --------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("runs/cls", exist_ok=True)

    # Same normalization used in training
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    # CIFAR-10 test set
    dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform)
    classes = dataset.classes
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0)

    # Load best trained model
    model = resnet18(num_classes=10)
    model.load_state_dict(torch.load("runs/cls/best_resnet18.pth", map_location=device))
    model.to(device)
    model.eval()
    print("✅ Model loaded for Grad-CAM")

    # Initialize Grad-CAM for last conv layer
    gradcam = GradCAM(model, target_layer_name="layer4")

    # Generate Grad-CAM for 5 random samples
    count = 0
    for img, label in loader:
        img, label = img.to(device), label.item()
        cam = gradcam.generate(img)

        # Resize CAM to 32x32 (CIFAR resolution)
        cam_resized = cv2.resize(cam, (32, 32))
        heatmap = plt.cm.jet(cam_resized)[:, :, :3]   # drop alpha

        # Denormalize image for visualization
        inv_mean = np.array([0.4914, 0.4822, 0.4465])
        inv_std = np.array([0.2023, 0.1994, 0.2010])
        npimg = img[0].cpu().numpy().transpose((1, 2, 0))
        npimg = (npimg * inv_std + inv_mean).clip(0, 1)

        # Overlay heatmap on original image
        overlay = 0.4 * heatmap + 0.6 * npimg
        overlay = np.clip(overlay, 0, 1)

        # Predict class
        pred = model(img).argmax(dim=1).item()

        # Save figure
        plt.figure(figsize=(3, 3))
        plt.imshow(overlay)
        plt.axis("off")
        plt.title(f"True: {classes[label]} | Pred: {classes[pred]}")
        out_path = f"runs/cls/gradcam_{classes[label]}.png"
        plt.savefig(out_path)
        plt.close()
        print(f"🖼️ Saved {out_path}")
        count += 1
        if count >= 5:
            break

    print("✅ Grad-CAM visualizations complete! Check runs/cls/")
