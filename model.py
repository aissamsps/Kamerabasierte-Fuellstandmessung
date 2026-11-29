import torch
import torch.nn as nn
from torchvision import models


class FillLevelNet(nn.Module):

    def __init__(self):

        super().__init__()

        
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )
#pretrained=True
      
        for param in self.model.parameters():
            param.requires_grad = False

        
        for param in self.model.layer4.parameters():
            param.requires_grad = True

        num_features = self.model.fc.in_features

        
        self.model.fc = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):

        return self.model(x)