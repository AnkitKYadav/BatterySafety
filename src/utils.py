# src/utils.py
import torch
import os
import yaml
import json
import pandas as pd

def load_config(config_path):
    # --- DEFINITIVE FIX ---
    # The config_path argument is the full path. Do not modify it.
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_workspace(model_name):
    workspace_dir = os.path.join("workspace", model_name)
    os.makedirs(workspace_dir, exist_ok=True)
    return workspace_dir

def save_checkpoint(state, is_best, workspace_dir):
    latest_path = os.path.join(workspace_dir, "latest_model.pth")
    torch.save(state, latest_path)
    if is_best:
        best_path = os.path.join(workspace_dir, "best_model.pth")
        torch.save(state, best_path)

def load_checkpoint(model, optimizer, workspace_dir, device):
    checkpoint_path = os.path.join(workspace_dir, "latest_model.pth")
    if not os.path.exists(checkpoint_path):
        print("No checkpoint found, starting from scratch.")
        return 0, 0.0, 1e9

    print(f"Resuming training from checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    status_path = os.path.join(workspace_dir, "status.json")
    if os.path.exists(status_path):
        with open(status_path, 'r') as f:
            status = json.load(f)
            return status.get('examples_trained', 0), status.get('best_val_accuracy', 0.0), status.get('best_val_loss', 1e9)
    return 0, 0.0, 1e9

def log_training(workspace_dir, epoch, examples_trained, train_loss, val_loss, val_accuracy):
    log_path = os.path.join(workspace_dir, "training_log.csv")
    log_entry = {
        'epoch': epoch, 'examples_trained': examples_trained,
        'avg_train_loss': train_loss, 'val_loss': val_loss, 'val_accuracy': val_accuracy
    }
    df = pd.DataFrame([log_entry])
    if not os.path.exists(log_path):
        df.to_csv(log_path, index=False)
    else:
        df.to_csv(log_path, mode='a', header=False, index=False)

def save_status(workspace_dir, examples_trained, best_val_accuracy, best_val_loss):
    status_path = os.path.join(workspace_dir, "status.json")
    status = {
        'examples_trained': examples_trained,
        'best_val_accuracy': best_val_accuracy,
        'best_val_loss': best_val_loss
    }
    with open(status_path, 'w') as f: json.dump(status, f, indent=2)