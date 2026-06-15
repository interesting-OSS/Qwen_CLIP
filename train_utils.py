import torch
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, config, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    loop = tqdm(loader, desc=f"Epoch {epoch+1}/Train", unit="batch", leave=False)
    for batch_idx, (images, texts, labels) in enumerate(loop):
        images = images.to(config.device, dtype=config.dtype)
        texts = texts.to(config.device)
        labels = labels.to(config.device, dtype=torch.long)
        batch_size = images.shape[0]

        logits = model(images, texts)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        loop.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{avg_acc:.4f}"})

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def validate_one_epoch(model, loader, criterion, config, epoch, desc="Val"):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_trues = []
    all_preds = []

    loop = tqdm(loader, desc=f"Epoch {epoch+1}/{desc}", unit="batch", leave=False)
    with torch.no_grad():
        for images, texts, labels in loop:
            images = images.to(config.device, dtype=config.dtype)
            texts = texts.to(config.device)
            labels = labels.to(config.device, dtype=torch.long)
            batch_size = images.shape[0]

            logits = model(images, texts)
            loss = criterion(logits, labels)

            total_loss += loss.item() * batch_size
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

            all_trues.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            avg_loss = total_loss / total_samples
            avg_acc = total_correct / total_samples
            loop.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{avg_acc:.4f}"})

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc, all_trues, all_preds
