import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


class FillLevelDataset(Dataset):

    def __init__(self, image_dir):

        self.image_dir = image_dir

        self.files = sorted([
            f for f in os.listdir(image_dir)
            if f.endswith((".png", ".jpg", ".jpeg"))
        ])
        #mittelwert der farbkanäle rgb
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        #standartabweichung der farbkanäle rgb
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        filename = self.files[idx]

        image = cv2.imread(
            os.path.join(self.image_dir, filename)
        )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(image, (224, 896))

        image = image.astype(np.float32) / 255.0

       #bild normalisieren
        image = (image - self.mean) / self.std

        image = np.transpose(image, (2, 0, 1))

        image = torch.from_numpy(image).float()

        level = float(os.path.splitext(filename)[0])

        level = torch.tensor([level], dtype=torch.float32)

        return image, level