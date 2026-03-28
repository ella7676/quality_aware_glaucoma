import torch
import torch.nn as nn
from torchvision import models

def get_model(device):
    model = models.resnet18(pretrained=True)
    # freeze semua layer
    for param in model.parameters():
        param.requires_grad = False
    # buka layer4 + fc
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True
    # ganti fc
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(device)
    return model