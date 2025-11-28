import torch
import torch.nn as nn
import torch.optim as optim

from config import get_config
from model import create_model
from dataset import get_dataloaders
from utils import train_one_epoch, validate

def main():
    cfg = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    train_loader, val_loader = get_dataloaders(
        cfg.data_dir, cfg.batch_size, cfg.num_workers
    )

    # Model
    model = create_model(cfg.num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)

    best_acc = 0.0

    # Training loop
    for epoch in range(cfg.epochs):
        print(f"\nEpoch {epoch+1}/{cfg.epochs}")
        print("-" * 20)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )

        print(f"TRAIN Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"VAL   Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), cfg.save_path)
            print("✔ Model improved — saved!")

    print(f"\nTraining complete. Best accuracy = {best_acc:.4f}")


if __name__ == "__main__":
    main()
