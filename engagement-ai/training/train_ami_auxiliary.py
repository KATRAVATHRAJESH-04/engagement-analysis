# ==============================================================================
# LEGACY / DEPRECATED — AMI Auxiliary Training Script
# ==============================================================================
# Trains the AMI_Auxiliary_MLP on AMI meeting data.
# OUT OF SCOPE for the current video-only engagement pipeline.
#
# Status      : DEPRECATED (AMI scope removed from active pipeline)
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

from models.datasets import AMIDataset
from models.architectures import AMI_Auxiliary_MLP

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    train_dataset = AMIDataset(args.manifest_path, split="train")
    val_dataset = AMIDataset(args.manifest_path, split="validation")

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    if len(train_dataset) == 0:
        print("Error: No training samples found. Check manifest path.")
        return

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Model, Loss, Optimizer
    model = AMI_Auxiliary_MLP(input_dim=163, shared_hidden_dims=[256, 128], dropout_rate=0.3).to(device)
    
    # Continuous targets use MSE, Binary targets use BCE with Logits
    criterion_cont = nn.MSELoss()
    criterion_bin = nn.BCEWithLogitsLoss()
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    epochs = 1 if args.dry_run else args.epochs

    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_loss_cont = 0.0
        train_loss_bin = 0.0
        total = 0

        print(f"Epoch {epoch+1}/{epochs}")
        for batch_idx, (features, cont_targets, bin_targets) in enumerate(tqdm(train_loader, desc="Training")):
            features = features.to(device)
            cont_targets = cont_targets.to(device)
            bin_targets = bin_targets.to(device)
            
            optimizer.zero_grad()
            cont_out, bin_out = model(features)
            
            loss_cont = criterion_cont(cont_out, cont_targets)
            loss_bin = criterion_bin(bin_out, bin_targets)
            
            # Combine losses
            loss = loss_cont + loss_bin
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * features.size(0)
            train_loss_cont += loss_cont.item() * features.size(0)
            train_loss_bin += loss_bin.item() * features.size(0)
            total += features.size(0)

            if args.dry_run:
                print("Dry-run: exiting training loop after 1 batch.")
                break

        train_loss = train_loss / total if total > 0 else 0
        train_loss_cont = train_loss_cont / total if total > 0 else 0
        train_loss_bin = train_loss_bin / total if total > 0 else 0

        # Validation
        model.eval()
        val_loss = 0.0
        val_loss_cont = 0.0
        val_loss_bin = 0.0
        val_total = 0

        with torch.no_grad():
            for batch_idx, (features, cont_targets, bin_targets) in enumerate(tqdm(val_loader, desc="Validation")):
                features = features.to(device)
                cont_targets = cont_targets.to(device)
                bin_targets = bin_targets.to(device)
                
                cont_out, bin_out = model(features)
                
                loss_cont = criterion_cont(cont_out, cont_targets)
                loss_bin = criterion_bin(bin_out, bin_targets)
                loss = loss_cont + loss_bin
                
                val_loss += loss.item() * features.size(0)
                val_loss_cont += loss_cont.item() * features.size(0)
                val_loss_bin += loss_bin.item() * features.size(0)
                val_total += features.size(0)

                if args.dry_run:
                    break
        
        val_loss = val_loss / val_total if val_total > 0 else 0
        val_loss_cont = val_loss_cont / val_total if val_total > 0 else 0
        val_loss_bin = val_loss_bin / val_total if val_total > 0 else 0

        print(f"Train Loss: {train_loss:.4f} (Cont: {train_loss_cont:.4f}, Bin: {train_loss_bin:.4f})")
        print(f"Val Loss: {val_loss:.4f} (Cont: {val_loss_cont:.4f}, Bin: {val_loss_bin:.4f})")

        if val_loss < best_val_loss and not args.dry_run:
            best_val_loss = val_loss
            os.makedirs("models/saved", exist_ok=True)
            torch.save(model.state_dict(), "models/saved/ami_best.pt")
            print("Saved new best model.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AMI Representation Learning MLP")
    parser.add_argument("--manifest_path", type=str, default="splits/ami_manifest.json")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dry-run", action="store_true", help="Run 1 batch to test pipeline")
    args = parser.parse_args()
    
    train(args)

