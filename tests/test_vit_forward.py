import torch
from vit_toolbox.models.vit import ViT
from vit_toolbox.models.crossvit import CrossViT

def test_vit_forward_shape():
    model = ViT(image_size=32, patch_size=4, num_classes=10, dim=64, depth=2, heads=4, mlp_dim=128)
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    assert y.shape == (2, 10)

def test_crossvit_forward_shape():
    model = CrossViT(image_size=32, num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    assert y.shape == (2, 10)
