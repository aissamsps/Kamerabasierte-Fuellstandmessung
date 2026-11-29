#(224, 896)
#
#"test.png"
import cv2
import torch
import numpy as np
import os
import matplotlib.pyplot as plt

from model import FillLevelNet

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


# ============================================================
# Einstellungen
# ============================================================

MODEL_PATH = "ergebnisse_224_896/Lauf1/best_model.pth"
IMAGE_PATH = "test535.png"

MAX_LEVEL = 980.0


# ============================================================
# Gerät
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

print("Aktueller Ordner:", os.getcwd())
print("IMAGE_PATH:", IMAGE_PATH)
print("Existiert Bild?", os.path.exists(IMAGE_PATH))


# ============================================================
# Modell laden
# ============================================================

model = FillLevelNet()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)
model.eval()

print("Modell erfolgreich geladen.")


# ============================================================
# Bild laden
# ============================================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Bild nicht gefunden: {IMAGE_PATH}"
    )

# BGR -> RGB
image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# Bild auf 224 x 224
# ============================================================

image = cv2.resize(
    image,
    (224, 896)
)

# Kopie für Grad-CAM
rgb_image = image.astype(
    np.float32
) / 255.0


# ============================================================
# Normalisierung
# ============================================================

image_normalized = (
    rgb_image -
    np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )
) / np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# ============================================================
# HWC -> CHW
# ============================================================

image_tensor = np.transpose(
    image_normalized,
    (2, 0, 1)
)


# ============================================================
# Tensor
# ============================================================

image_tensor = torch.from_numpy(
    image_tensor
).float().unsqueeze(0)

image_tensor = image_tensor.to(device)


# ============================================================
# Vorhersage
# ============================================================

with torch.no_grad():

    prediction = model(
        image_tensor
    )

prediction_normalized = prediction.item()

fill_level_mm = (
    prediction_normalized * MAX_LEVEL
)

fill_level_mm = max(
    0.0,
    min(fill_level_mm, MAX_LEVEL)
)

print()
print("--------------------------------")
print("Vorhersage")
print("--------------------------------")
print(
    f"Normalisierte Vorhersage: "
    f"{prediction_normalized:.4f}"
)
print(
    f"Vorhergesagter Füllstand: "
    f"{fill_level_mm:.1f} mm"
)
print("--------------------------------")


# ============================================================
# GRAD-CAM
# ============================================================

print()
print("Starte Grad-CAM...")


# WICHTIG:
# Dein ResNet befindet sich in model.model
#
# Deshalb:
# model.model.layer4[-1]

target_layers = [
    model.model.layer4[-1]
]


# ============================================================
# Regression Target
# ============================================================

class RegressionTarget:

    def __call__(self, model_output):

        return model_output.squeeze()


targets = [
    RegressionTarget()
]


# ============================================================
# Grad-CAM berechnen
# ============================================================

with GradCAM(
    model=model,
    target_layers=target_layers
) as cam:

    grayscale_cam = cam(
        input_tensor=image_tensor,
        targets=targets
    )

    grayscale_cam = grayscale_cam[0]


# ============================================================
# Grad-CAM Overlay
# ============================================================

visualization = show_cam_on_image(
    rgb_image,
    grayscale_cam,
    use_rgb=True
)


# ============================================================
# Darstellung
# ============================================================

plt.figure(
    figsize=(15, 5)
)


# Original
plt.subplot(1, 3, 1)

plt.imshow(
    rgb_image
)

plt.title(
    f"Originalbild\n"
    f"Vorhersage: {fill_level_mm:.1f} mm"
)

plt.axis("off")


# Heatmap
plt.subplot(1, 3, 2)

plt.imshow(
    grayscale_cam,
    cmap="jet"
)

plt.title(
    "Grad-CAM"
)

plt.axis("off")


# Overlay
plt.subplot(1, 3, 3)

plt.imshow(
    visualization
)

plt.title(
    "Grad-CAM Overlay"
)

plt.axis("off")


plt.tight_layout()

plt.show()


# ============================================================
# Bild speichern
# ============================================================

output_path = "gradcam908_result.png"

visualization_bgr = cv2.cvtColor(
    visualization,
    cv2.COLOR_RGB2BGR
)

cv2.imwrite(
    output_path,
    visualization_bgr
)

print()
print(
    f"Grad-CAM gespeichert unter: "
    f"{output_path}"
)

