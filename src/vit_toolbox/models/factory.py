import torch
from torchvision import models
from vit_toolbox.models.vit import ViT
from vit_toolbox.models.crossvit import CrossViT

def build_model(name, num_classes, image_size=32):
    name = name.lower()
    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "vit":
        return ViT(image_size=image_size, patch_size=4, num_classes=num_classes, dim=128, depth=6, heads=8,
                   mlp_dim=256, dropout=0.1, emb_dropout=0.1)
    if name == "crossvit":
        return CrossViT(image_size=image_size, num_classes=num_classes)
    raise ValueError(f"Unknown model name: {name}")
