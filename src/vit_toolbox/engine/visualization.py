from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from vit_toolbox.data.datasets import denormalize_cifar10

def _to_numpy_image(image):
    image = denormalize_cifar10(image.detach().cpu()).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()

@torch.no_grad()
def save_vit_attention_overlays(model, loader, device, out_dir, max_images=8):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not hasattr(model, "get_last_attention_map"):
        raise ValueError("Attention visualization is only supported for ViT.")

    model.eval()
    saved = 0
    for images, _ in loader:
        images = images.to(device)
        attention = model.get_last_attention_map(images).mean(dim=1)
        grid_size = model.grid_size

        for idx in range(images.size(0)):
            base_img = _to_numpy_image(images[idx])
            attn_map = attention[idx].reshape(1, 1, grid_size, grid_size)
            attn_map = F.interpolate(attn_map, size=(model.image_size, model.image_size), mode="bilinear", align_corners=False)
            attn_map = attn_map.squeeze().cpu().numpy()

            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(base_img)
            ax.imshow(attn_map, cmap="jet", alpha=0.45)
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_dir / f"attention_overlay_{saved:03d}.png", dpi=180, bbox_inches="tight", pad_inches=0)
            plt.close(fig)

            saved += 1
            if saved >= max_images:
                return
