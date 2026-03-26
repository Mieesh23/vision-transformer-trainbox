# Vision Transformer Toolbox

A PyTorch repository for image classification with **ResNet18**, **Vision Transformer (ViT)**, and **CrossViT**, including **attention extraction and visualization** utilities.

## Highlights

- Native PyTorch / torchvision implementation
- CIFAR-10 and ImageFolder support
- ViT self-attention implementation
- CrossViT cross-attention between multi-scale token streams
- Training, validation, test, and checkpointing
- Attention map extraction and heatmap overlays
- Configurable CLI for experiments

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train a ViT on CIFAR-10:

```bash
PYTHONPATH=src python -m vit_toolbox.cli \
  --model vit \
  --dataset cifar10 \
  --epochs 10 \
  --batch-size 128 \
  --lr 3e-4 \
  --optimizer adamw \
  --output-dir outputs/vit_cifar10
```

Train a CrossViT:

```bash
PYTHONPATH=src python -m vit_toolbox.cli \
  --model crossvit \
  --dataset cifar10 \
  --epochs 10 \
  --batch-size 128 \
  --lr 3e-4 \
  --optimizer adamw \
  --output-dir outputs/crossvit_cifar10
```

Generate attention overlays:

```bash
PYTHONPATH=src python -m vit_toolbox.cli \
  --model vit \
  --dataset cifar10 \
  --mode visualize-attention \
  --checkpoint outputs/vit_cifar10/best.pt \
  --output-dir outputs/vit_attention
```

## Notes on attention visualization

Attention heatmaps can look unintuitive if the wrong tensor is used or the patch-grid mapping is off. This repo extracts the **last self-attention block**, averages across heads, selects the **class-token-to-patch** attention, reshapes it to the patch grid, upsamples it, and overlays it on the original image. That makes the visualization more interpretable.

## Supported datasets

- `cifar10`
- `imagefolder` for Tiny ImageNet or custom folder-based datasets

## Typical outputs

- `best.pt` / `last.pt`
- `metrics.json`
- `training_curves.png`
- `attention_overlay_*.png`

## License

MIT
