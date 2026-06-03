# src/test.py
import torch
from torch.utils.data import DataLoader
import argparse
import os
import numpy as np
from tqdm import tqdm
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from data_utils import BatteryDataset, custom_collate_fn
from models.transformer import TransformerModel
from models.lstm import LSTMModel
from models.rnn import RNNModel
from models.mlp import MLPModel
from utils import load_config

MODEL_MAP_DL = {
    "transformer": TransformerModel, "lstm": LSTMModel,
    "rnn": RNNModel, "mlp": MLPModel,
}
CLASS_NAMES = ['Normal', 'Abnormal']

def plot_confusion_matrix(y_true, y_pred, model_name, workspace_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel('Predicted Label'); plt.ylabel('True Label')
    plt.title(f'Confusion Matrix - {model_name.upper()}')
    output_path = os.path.join(workspace_dir, 'final_confusion_matrix.png')
    plt.savefig(output_path)
    print(f"\nConfusion matrix saved to '{output_path}'")
    plt.close()

def test_dl_model(config, workspace_dir):
    checkpoint_path = os.path.join(workspace_dir, "best_model.pth")
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: No best_model.pth found for {config['name']}. Please train the model first.")
        return [], []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")
    
    model = MODEL_MAP_DL[config['architecture']](config['model_params'], {})
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device); model.eval()

    test_loader = DataLoader(BatteryDataset("data/processed/test_manifest.json"), 
                             batch_size=config['batch_size'], num_workers=0,
                             collate_fn=custom_collate_fn)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Testing {config['name']}"):
            inputs = batch['input_window'].to(device)
            labels = batch['label']
            outputs = model(input_window=inputs, masked_input=inputs, next_step_input=inputs)
            preds = torch.argmax(outputs['classification'], dim=1)
            all_preds.extend(preds.cpu().numpy()); all_labels.extend(labels.numpy())

    return all_labels, all_preds

def test_sklearn_model(model_type, workspace_dir):
    model_path = os.path.join(workspace_dir, "best_model.joblib")
    if not os.path.exists(model_path):
        print(f"ERROR: No best_model.joblib found for {model_type}. Please train the model first.")
        return [], []
        
    print(f"Loading scikit-learn model: {model_type}"); model = joblib.load(model_path)
    
    print("Loading test data into memory for scikit-learn model...")
    test_dataset = BatteryDataset("data/processed/test_manifest.json")
    X_test_list, y_test_list = [], []
    
    # --- DEFINITIVE FIX ---
    num_test_samples_requested = 100000
    num_samples = min(num_test_samples_requested, len(test_dataset))
    print(f"Using {num_samples:,} samples for testing (requested: {num_test_samples_requested:,}, available: {len(test_dataset):,})")

    test_indices = np.random.choice(len(test_dataset), num_samples, replace=False)
    for i in tqdm(test_indices, desc="Preparing test data"):
        sample = test_dataset[i]
        X_test_list.append(sample['input_window'].numpy().flatten())
        y_test_list.append(sample['label'].item())
        
    X_test, y_test = np.array(X_test_list), np.array(y_test_list)
    
    print("Running predictions..."); y_pred = model.predict(X_test)
    return y_test, y_pred

def main():
    parser = argparse.ArgumentParser(description="BatterySafetyProject Testing Script")
    parser.add_argument("model_name", type=str, help="The unique 'name' of the model from its config file (e.g., 'transformer_large_v1').")
    args = parser.parse_args()
    
    config_path = None
    for f in os.listdir("configs"):
        if f.endswith('.yaml'):
            try:
                temp_config = load_config(os.path.join("configs", f))
                if temp_config.get('name') == args.model_name:
                    config_path = os.path.join("configs", f)
                    break
            except Exception: continue

    if config_path is None:
        print(f"Error: Could not find a config file with name: '{args.model_name}'"); return
        
    config = load_config(config_path)
    architecture = config['architecture']
    workspace_dir = f"workspace/{args.model_name}"
    
    if architecture in ["random_forest", "knn"]:
        true_labels, pred_labels = test_sklearn_model(architecture, workspace_dir)
    elif architecture in MODEL_MAP_DL:
        true_labels, pred_labels = test_dl_model(config, workspace_dir)
    else:
        print(f"Architecture '{architecture}' not recognized."); return
        
    if len(true_labels) == 0: print("Testing aborted."); return

    print("\n" + "="*50); print(f"PERFORMANCE ANALYSIS: {args.model_name.upper()}"); print("="*50)
    print("\nClassification Report:")
    print(classification_report(true_labels, pred_labels, target_names=CLASS_NAMES, digits=4, zero_division=0))
    plot_confusion_matrix(true_labels, pred_labels, args.model_name, workspace_dir)

if __name__ == "__main__":
    main()