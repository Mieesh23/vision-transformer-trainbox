import argparse
import torch
from torch import nn, optim

from vit_toolbox.data.datasets import create_dataloaders
from vit_toolbox.engine.trainer import train_one_epoch, evaluate, save_checkpoint
from vit_toolbox.engine.visualization import save_vit_attention_overlays
from vit_toolbox.models.factory import build_model
from vit_toolbox.utils.io import ensure_dir, save_json
from vit_toolbox.utils.logging import info
from vit_toolbox.utils.plots import plot_curves
from vit_toolbox.utils.reproducibility import set_seed

def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate ResNet18, ViT, and CrossViT.")
    parser.add_argument("--model", type=str, default="vit", choices=["resnet18", "vit", "crossvit"])
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "imagefolder"])
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "visualize-attention"])
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["sgd", "adamw"])
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--output-dir", type=str, default="outputs/run")
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()

def resolve_device(requested):
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def create_optimizer(name, model, lr, momentum, weight_decay):
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(name)

def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return payload

def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = ensure_dir(args.output_dir)

    info(f"Using device: {device}")
    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        dataset_name=args.dataset,
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
    )

    model = build_model(args.model, num_classes=len(class_names), image_size=args.image_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(args.optimizer, model, args.lr, args.momentum, args.weight_decay)

    if args.checkpoint:
        info(f"Loading checkpoint from {args.checkpoint}")
        load_checkpoint(args.checkpoint, model, optimizer=optimizer, map_location=device)

    if args.mode == "visualize-attention":
        if args.model != "vit":
            raise ValueError("Attention visualization mode currently supports only --model vit.")
        save_vit_attention_overlays(model, val_loader, device=device, out_dir=output_dir / "attention_overlays")
        return

    train_losses, val_losses, val_accs = [], [], []
    best_val_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        info(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, split_name="val")

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        info(f"train_loss={train_loss:.4f} train_acc={100*train_acc:.2f}% val_loss={val_loss:.4f} val_acc={100*val_acc:.2f}%")
        save_checkpoint(model, optimizer, epoch, metrics, output_dir / "last.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, metrics, output_dir / "best.pt")
            info(f"New best checkpoint saved with val_acc={100*val_acc:.2f}%.")

    test_loss, test_acc = evaluate(model, test_loader, criterion, device, split_name="test")
    summary = {
        "model": args.model,
        "dataset": args.dataset,
        "epochs": args.epochs,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
    }
    save_json(summary, output_dir / "metrics.json")
    plot_curves(train_losses, val_losses, val_accs, output_dir / "training_curves.png")
    info(f"Final test accuracy: {100 * test_acc:.2f}%")

if __name__ == "__main__":
    main()
