import os
import re
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import scipy.io
import matplotlib
matplotlib.use('Agg')  # non-GUI backend
import matplotlib.pyplot as plt
import pandas as pd

# ----------------------------
# CSRNet Definition
# ----------------------------
class CSRNet(nn.Module):
    def __init__(self):
        super(CSRNet, self).__init__()
        self.frontend_feat = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512]
        self.frontend = self._make_layers(self.frontend_feat)
        self.backend_feat = [512, 512, 512, 256, 128, 64]
        self.backend = self._make_layers(self.backend_feat, in_channels=512, dilation=True)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x

    def _make_layers(self, cfg, in_channels=3, batch_norm=False, dilation=False):
        layers = []
        for x in cfg:
            if x == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                dilation_rate = 2 if dilation else 1
                layers.append(nn.Conv2d(in_channels, x, kernel_size=3, padding=dilation_rate, dilation=dilation_rate))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(x))
                layers.append(nn.ReLU(inplace=True))
                in_channels = x
        return nn.Sequential(*layers)

# ----------------------------
# Device & Model
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CSRNet().to(device)
model.eval()
weights_path = "weights.pth"
if not os.path.exists(weights_path):
    raise FileNotFoundError(f"CSRNet weights not found at {weights_path}")
model.load_state_dict(torch.load(weights_path, map_location=device))

# ----------------------------
# Preprocess image
# ----------------------------
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert('RGB')
    image_resized = image.resize((1024, 768))
    return image_resized, transform(image_resized).unsqueeze(0)

# ----------------------------
# Predict and visualize
# ----------------------------
def predict_and_visualize(image_path, ground_truth_path=None):
    image, input_tensor = preprocess_image(image_path)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        density_map = model(input_tensor).squeeze().cpu().numpy()

    # Prepare output path
    output_dir = os.path.join("static", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, f"output_{filename}")

    # Plot
    plt.figure(figsize=(18, 6))

    # Input image + ground truth points
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    actual_count = None
    if ground_truth_path:
        gt_data = scipy.io.loadmat(ground_truth_path)
        points = gt_data['image_info'][0][0][0][0][0]
        actual_count = len(points)
        plt.scatter(points[:, 0], points[:, 1], c='red', s=10, label='Ground Truth')
        plt.legend()
    plt.title("Input Image with Ground Truth" if ground_truth_path else "Input Image")
    plt.axis('off')

    # Density map
    plt.subplot(1, 2, 2)
    plt.imshow(density_map, cmap='jet')
    plt.colorbar(label='Density')
    plt.title("Predicted Density Map")
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(output_path)  # Save figure to static/outputs
    plt.close()

    predicted_count = round(np.sum(density_map))
    return output_path, predicted_count, actual_count

# ----------------------------
# Metrics
# ----------------------------
def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def calculate_metrics(image_paths, ground_truth_paths):
    results = []

    for img_path, gt_path in zip(image_paths, ground_truth_paths):
        _, image_tensor = preprocess_image(img_path)
        image_tensor = image_tensor.to(device)

        with torch.no_grad():
            density_map = model(image_tensor).squeeze().cpu().numpy()

        estimated_count = np.sum(density_map)
        gt_data = scipy.io.loadmat(gt_path)
        points = gt_data['image_info'][0][0][0][0][0]
        actual_count = len(points)

        mae_img = abs(estimated_count - actual_count)
        mse_img = (estimated_count - actual_count) ** 2
        rel_error = (mae_img / actual_count) * 100 if actual_count > 0 else 0

        results.append({
            'Image': os.path.basename(img_path),
            'Estimated Count': round(estimated_count),
            'Actual Count': actual_count,
            'MAE': round(mae_img, 2),
            'MSE': round(mse_img, 2),
            'Relative Error (%)': round(rel_error, 2)
        })

    df = pd.DataFrame(results)
    estimated_counts = np.array([r['Estimated Count'] for r in results])
    actual_counts = np.array([r['Actual Count'] for r in results])
    mae_total = round(np.mean(np.abs(estimated_counts - actual_counts)), 2)
    mse_total = round(np.mean((estimated_counts - actual_counts) ** 2), 2)
    rel_error_total = round(np.mean(np.abs(estimated_counts - actual_counts) / actual_counts * 100), 2)

    return df, mae_total, mse_total, rel_error_total
