from pathlib import Path
import torch
from tqdm import tqdm

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss, running_correct, running_total = 0.0, 0, 0
    progress = tqdm(loader, desc="train", leave=False)
    for images, targets in progress:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        running_correct += (preds == targets).sum().item()
        running_total += targets.size(0)
        progress.set_postfix(loss=running_loss / max(1, running_total), acc=100.0 * running_correct / max(1, running_total))
    return running_loss / running_total, running_correct / running_total

@torch.no_grad()
def evaluate(model, loader, criterion, device, split_name="val"):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    progress = tqdm(loader, desc=split_name, leave=False)
    for images, targets in progress:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        progress.set_postfix(loss=total_loss / max(1, total), acc=100.0 * correct / max(1, total))
    return total_loss / total, correct / total

def save_checkpoint(model, optimizer, epoch, metrics, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
    }, path)
