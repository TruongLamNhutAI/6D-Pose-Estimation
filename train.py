"""
Module: train.py
Description: Main training loop with Validation, Early Stopping, and Checkpointing.
"""

import os
import torch
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset, DataLoader
from torch.utils.data.dataloader import default_collate

# Import custom modules
from dataset import DenseFusionDataset, train_transform, compute_translation_stats
from model import PoseNet, PoseLoss
from metrics import normalize_pose_labels

class EarlyStopping:
    """ Stops training if validation loss doesn't improve after a given patience. """
    def __init__(self, patience=10, min_delta=1e-5, save_path="weights/best_model.pth"):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.best_val_loss = float("inf") 
        self.counter = 0

        # Ensure directory exists
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

    def __call__(self, val_loss, model):
        if val_loss < self.best_val_loss - self.min_delta:
            self.best_val_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.save_path)
            print(f"✅ Best model saved to: {self.save_path} (Val Loss: {val_loss:.6f})")
        else:
            self.counter += 1
            print(f"⚠️ EarlyStopping counter: {self.counter} / {self.patience}")
            if self.counter >= self.patience:
                print("🛑 Early Stopping triggered!")
                return True
        return False

def custom_collate_fn(batch):
    """ Filter out None items (corrupted images) before collating into a batch. """
    batch = [item for item in batch if item is not None]
    return default_collate(batch) if batch else None

def main():
    # ================= 1. CONFIGURATION =================
    TRAIN_DIR = "dataset/lm_train/train" # UPDATE THIS PATH
    SCENE_ID = "000015"
    BATCH_SIZE = 8
    EPOCHS = 100
    LEARNING_RATE = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing Training on {device}...")

    # ================= 2. DATA PREPARATION =================
    train_dataset_full = DenseFusionDataset(TRAIN_DIR, scene_id=SCENE_ID, transform=train_transform)
    eval_train_dataset = DenseFusionDataset(TRAIN_DIR, scene_id=SCENE_ID, transform=None)
    
    indices = list(range(len(train_dataset_full)))
    train_idx, val_idx = train_test_split(indices, test_size=0.1, random_state=42, shuffle=True)
    
    train_dataset = Subset(train_dataset_full, train_idx)
    val_dataset = Subset(eval_train_dataset, val_idx)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=custom_collate_fn)
    
    print(f"Dataset Split: {len(train_dataset)} Train | {len(val_dataset)} Validation")

    # Calculate Global Mean & Std for Translation Normalization
    mean_t_global, std_t_global = compute_translation_stats(train_loader, device)
    print(f"Training Mean: {mean_t_global.cpu().numpy().tolist()}")
    print(f"Training Std:  {std_t_global.cpu().numpy().tolist()}")

    # ================= 3. MODEL & OPTIMIZER =================
    model = PoseNet().to(device)
    criterion = PoseLoss(quat_weight=10.0, translation_weight=1.0).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    early_stopping = EarlyStopping(patience=10, save_path="weights/PoseNet_model_15.pth")

    # ================= 4. TRAINING LOOP =================
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            if batch is None: continue
            rgb, depth, mask, gt_pose = [x.to(device) for x in batch]
            
            optimizer.zero_grad()
            pred_pose, _ = model(rgb, depth, mask)
            
            # Normalize Ground Truth Translation before calculating Loss
            gt_pose_norm = normalize_pose_labels(gt_pose, mean_t_global, std_t_global, mode="normalize")
            
            loss, q_loss, t_loss = criterion(pred_pose, gt_pose_norm)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if batch is None: continue
                rgb, depth, mask, gt_pose = [x.to(device) for x in batch]
                
                pred_pose, _ = model(rgb, depth, mask)
                gt_pose_norm = normalize_pose_labels(gt_pose, mean_t_global, std_t_global, mode="normalize")
                
                loss, _, _ = criterion(pred_pose, gt_pose_norm)
                val_loss += loss.item()
                
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if early_stopping(avg_val_loss, model):
            break

if __name__ == "__main__":
    main()