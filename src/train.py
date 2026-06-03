# src/train.py
import torch
import torch.optim as optim
import argparse
import os
import numpy as np
from tqdm import tqdm
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, SubsetRandomSampler

from data_utils import get_dataloader, BatteryDataset, custom_collate_fn
from models.transformer import TransformerModel
from models.lstm import LSTMModel
from models.rnn import RNNModel
from models.mlp import MLPModel
from utils import load_config, setup_workspace, save_checkpoint, load_checkpoint, log_training, save_status

MODEL_MAP_DL = {
    "transformer": TransformerModel, "lstm": LSTMModel,
    "rnn": RNNModel, "mlp": MLPModel,
}

def move_batch_to_device(batch, device):
    for key, value in batch.items():
        if isinstance(value, torch.Tensor): batch[key] = value.to(device)
        elif isinstance(value, list): batch[key] = [v.to(device) for v in value]
    return batch

def validate(model, val_loader, device):
    model.eval()
    total_loss, total_accuracy, total_samples = 0, 0, 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            batch = move_batch_to_device(batch, device)
            outputs = model(**batch)
            loss, _, _ = model.compute_loss(outputs, batch)
            total_loss += loss.item() * batch['label'].size(0)
            preds = torch.argmax(outputs['classification'], dim=1)
            total_accuracy += (preds == batch['label']).sum().item()
            total_samples += batch['label'].size(0)
    return (total_loss / total_samples if total_samples > 0 else 0), \
           (total_accuracy / total_samples if total_samples > 0 else 0)

def train_dl_model(config, workspace_dir, resume):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = MODEL_MAP_DL[config['architecture']](config['model_params'], config.get('aux_weights', {}))
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
    
    start_examples_trained, best_val_accuracy, best_val_loss = 0, 0.0, 1e9
    if resume:
        start_examples_trained, best_val_accuracy, best_val_loss = load_checkpoint(model, optimizer, workspace_dir, device)
        
    train_loader = get_dataloader("data/processed/train_manifest.json", config['batch_size'], num_workers=6)
    val_dataset = BatteryDataset("data/processed/val_manifest.json")
    
    if not resume and start_examples_trained == 0:
        print("\n--- Running Initial Validation (Step 0) ---")
        val_indices = np.random.choice(len(val_dataset), min(1000, len(val_dataset)), replace=False)
        temp_val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], 
                                     sampler=SubsetRandomSampler(val_indices),
                                     collate_fn=train_loader.collate_fn, num_workers=0)
        val_loss, val_accuracy = validate(model, temp_val_loader, device)
        print(f"Initial Validation: Val Loss={val_loss:.4f}, Val Acc={val_accuracy:.4f}")
        log_training(workspace_dir, 0, 0, 0.0, val_loss, val_accuracy)
        best_val_accuracy = val_accuracy; best_val_loss = val_loss
        save_status(workspace_dir, 0, best_val_accuracy, best_val_loss)

    examples_trained = start_examples_trained
    last_validation_point = (examples_trained // 100000) * 100000
    start_epoch = examples_trained // len(train_loader.dataset) if len(train_loader.dataset) > 0 else 0
    
    for epoch in range(start_epoch, config['num_epochs']):
        model.train()
        running_train_loss, steps = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['num_epochs']}")
        
        for i, batch in enumerate(pbar):
            if examples_trained < start_examples_trained:
                examples_trained += config['batch_size']; continue
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad()
            outputs = model(**batch)
            total_loss, loss_c, aux_losses = model.compute_loss(outputs, batch)
            if torch.isnan(total_loss):
                print(f"Warning: NaN loss detected. Skipping batch."); continue
            total_loss.backward(); optimizer.step()
            running_train_loss += total_loss.item(); steps += 1
            pbar.set_postfix(loss=total_loss.item(), cls_loss=loss_c)
            examples_trained += config['batch_size']
            
            if examples_trained >= last_validation_point + 100000:
                val_indices = np.random.choice(len(val_dataset), min(1000, len(val_dataset)), replace=False)
                temp_val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], 
                                             sampler=SubsetRandomSampler(val_indices),
                                             collate_fn=train_loader.collate_fn, num_workers=0)
                val_loss, val_accuracy = validate(model, temp_val_loader, device)
                avg_train_loss = running_train_loss / steps if steps > 0 else 0
                
                print(f"\nValidation at {examples_trained:,} examples: Val Loss={val_loss:.4f}, Val Acc={val_accuracy:.4f}")
                log_training(workspace_dir, epoch+1, examples_trained, avg_train_loss, val_loss, val_accuracy)
                is_best = val_accuracy > best_val_accuracy
                if is_best:
                    best_val_accuracy = val_accuracy; best_val_loss = val_loss
                save_checkpoint({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()}, is_best, workspace_dir)
                save_status(workspace_dir, examples_trained, best_val_accuracy, best_val_loss)
                model.train()
                last_validation_point = examples_trained

def train_sklearn_model(config, workspace_dir, model_type):
    model_path = os.path.join(workspace_dir, "best_model.joblib")
    if os.path.exists(model_path):
        print("Scikit-learn model already trained. Skipping."); return

    print("Loading data into memory for scikit-learn training...")
    train_dataset = BatteryDataset("data/processed/train_manifest.json")
    
    # --- DEFINITIVE FIX ---
    # Ensure num_samples does not exceed the dataset size
    num_samples_requested = config.get('num_samples_for_training', 100000)
    num_samples = min(num_samples_requested, len(train_dataset))
    print(f"Using {num_samples:,} samples for training (requested: {num_samples_requested:,}, available: {len(train_dataset):,})")
    
    indices = np.random.choice(len(train_dataset), num_samples, replace=False)
    X_list, y_list = [], []
    for i in tqdm(indices, desc="Preparing data"):
        sample = train_dataset[i]
        X_list.append(sample['input_window'].numpy().flatten())
        y_list.append(sample['label'].item())
    X, y = np.array(X_list), np.array(y_list)
    
    if model_type == 'random_forest':
        print("Training RandomForestClassifier..."); model = RandomForestClassifier(**config['sklearn_params'])
        model.fit(X, y)
        joblib.dump(model, model_path); print(f"Model saved to {model_path}")

    elif model_type == 'knn':
        print("Finding best K for KNeighborsClassifier..."); X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        best_k, best_acc = -1, 0.0
        for k in config['sklearn_params']['n_neighbors_list']:
            print(f"  Testing K={k}..."); knn = KNeighborsClassifier(n_neighbors=k, n_jobs=config['sklearn_params']['n_jobs'])
            knn.fit(X_train, y_train); y_pred = knn.predict(X_val); acc = accuracy_score(y_val, y_pred)
            print(f"    -> Validation Accuracy: {acc:.4f}")
            if acc > best_acc: best_acc = acc; best_k = k
        print(f"\nBest K is {best_k}. Training final model..."); final_knn = KNeighborsClassifier(n_neighbors=best_k, n_jobs=config['sklearn_params']['n_jobs'])
        final_knn.fit(X, y); joblib.dump(final_knn, model_path)
        print(f"KNN model saved to {model_path}")
        with open(os.path.join(workspace_dir, "best_k.txt"), 'w') as f: f.write(f"Best K: {best_k}\nVal Acc: {best_acc}\n")

def main():
    parser = argparse.ArgumentParser(description="BatterySafetyProject Training Script")
    parser.add_argument("config_file", type=str, help="Path to the model's YAML config file.")
    parser.add_argument("--resume", action="store_true", help="Resume training from the latest checkpoint.")
    args = parser.parse_args()

    if not os.path.exists(args.config_file):
        print(f"Error: Config file not found at '{args.config_file}'"); return
    
    config = load_config(args.config_file)
    model_name = config['name']
    architecture = config['architecture']
    workspace_dir = setup_workspace(model_name)
    
    if architecture in MODEL_MAP_DL:
        train_dl_model(config, workspace_dir, args.resume)
    elif architecture in ["random_forest", "knn"]:
        train_sklearn_model(config, workspace_dir, architecture)
    else:
        print(f"Architecture '{architecture}' not recognized.")

if __name__ == "__main__":
    main()