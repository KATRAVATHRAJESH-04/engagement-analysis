# ==============================================================================
# LEGACY / DEPRECATED — DAiSEE MLP Training Script
# ==============================================================================
# Trains a non-temporal MLP on old 136-dim clip-level features.
# The canonical pipeline uses a Temporal Transformer on [32,F] sequences.
#
# Status      : DEPRECATED
# Replacement : A new training script will be created after sequence validation.
# Safe to delete after the video-only pipeline is validated end-to-end.
# ==============================================================================
import argparse
import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.datasets import DAiSEEDataset
from models.architectures import DAiSEE_MLP

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    train_dataset = DAiSEEDataset(args.manifest_path, split="train")
    val_dataset = DAiSEEDataset(args.manifest_path, split="validation")

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    if len(train_dataset) == 0:
        print("Error: No training samples found. Check manifest path.")
        return

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Model, Loss, Optimizer
    model = DAiSEE_MLP(input_dim=136, hidden_dims=[256, 128], dropout_rate=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    epochs = 1 if args.dry_run else args.epochs

    best_val_acc = 0.0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        print(f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (features, labels) in enumerate(tqdm(train_loader, desc="Training")):
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * features.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if args.dry_run:
                print("Dry-run: exiting training loop after 1 batch.")
                break

        train_acc = 100. * correct / total if total > 0 else 0
        train_loss = train_loss / total if total > 0 else 0

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_idx, (features, labels) in enumerate(tqdm(val_loader, desc="Validation")):
                features, labels = features.to(device), labels.to(device)
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * features.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

                if args.dry_run:
                    break
        
        val_acc = 100. * val_correct / val_total if val_total > 0 else 0
        val_loss = val_loss / val_total if val_total > 0 else 0

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc and not args.dry_run:
            best_val_acc = val_acc
            os.makedirs("models/saved", exist_ok=True)
            torch.save(model.state_dict(), "models/saved/daisee_best.pt")
            print("Saved new best model.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DAiSEE Engagement MLP")
    parser.add_argument("--manifest_path", type=str, default="splits/daisee_manifest.json")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dry-run", action="store_true", help="Run 1 batch to test pipeline")
    args = parser.parse_args()
    
    train(args)

