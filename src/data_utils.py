# src/data_utils.py
import torch
from torch.utils.data import Dataset, DataLoader
import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

WINDOW_SIZE = 100
MASK_FRACTION = 0.15
MASK_VALUE = -1.0

def create_manifests(val_split_ratio=0.02, test_split_ratio=0.1):
    processed_dir = "data/processed"
    if os.path.exists(os.path.join(processed_dir, "train_manifest.json")):
        print("Manifest files already exist. Skipping creation."); return

    print("Creating data manifests...")
    all_files = []
    for source_dir in ["pybamm_cycles", "mendeley_train_cycles"]:
        full_path = os.path.join("data/raw", source_dir)
        if not os.path.exists(full_path): continue
        for filename in tqdm(os.listdir(full_path), desc=f"Scanning {source_dir}"):
            if filename.endswith(".csv"):
                try:
                    label = pd.read_csv(os.path.join(full_path, filename), nrows=1)['Label'].iloc[0]
                    all_files.append([os.path.join(full_path, filename), int(label)])
                except Exception: pass
    
    os.makedirs(processed_dir, exist_ok=True)
    
    labels = [item[1] for item in all_files]
    temp_train_files, test_files = train_test_split(
        all_files, test_size=test_split_ratio, random_state=42, stratify=labels)
    temp_train_labels = [item[1] for item in temp_train_files]
    train_files, val_files = train_test_split(
        temp_train_files, test_size=val_split_ratio / (1 - test_split_ratio), 
        random_state=42, stratify=temp_train_labels)

    with open(os.path.join(processed_dir, "train_manifest.json"), 'w') as f: json.dump(train_files, f)
    with open(os.path.join(processed_dir, "val_manifest.json"), 'w') as f: json.dump(val_files, f)
    with open(os.path.join(processed_dir, "test_manifest.json"), 'w') as f: json.dump(test_files, f)
    print(f"Created manifests: train ({len(train_files)}), validation ({len(val_files)}), test ({len(test_files)}).")

class BatteryDataset(Dataset):
    def __init__(self, manifest_path):
        if not os.path.exists(manifest_path): create_manifests()
        with open(manifest_path, 'r') as f: self.manifest = json.load(f)
        self.features = ['Voltage[V]', 'Current[A]', 'Temperature[C]']
        
    def __len__(self): return len(self.manifest)
        
    def __getitem__(self, idx):
        file_path, label = self.manifest[idx]
        try:
            df = pd.read_csv(file_path)
            data_np = df[self.features].to_numpy(dtype=np.float32)
            
            mean, std = np.mean(data_np, axis=0), np.std(data_np, axis=0)
            std[std == 0] = 1.0
            data_normalized = (data_np - mean) / std
            
            num_windows = len(data_normalized) - WINDOW_SIZE
            if num_windows <= 0: return self.__getitem__(np.random.randint(0, len(self)))
            
            start_idx = np.random.randint(0, num_windows)
            window = data_normalized[start_idx : start_idx + WINDOW_SIZE]
            
            masked_window = window.copy()
            mask = np.random.rand(WINDOW_SIZE, len(self.features)) < MASK_FRACTION
            masked_window[mask] = MASK_VALUE
            
            return {
                "input_window": torch.from_numpy(window),
                "masked_input": torch.from_numpy(masked_window),
                "mask_indices": torch.from_numpy(mask),
                "masked_target": torch.from_numpy(window[mask]),
                "next_step_input": torch.from_numpy(window[:-1]),
                "next_step_target": torch.from_numpy(window[1:]),
                "label": torch.tensor(label, dtype=torch.long)
            }
        except Exception:
            return self.__getitem__(np.random.randint(0, len(self)))

# --- DEFINITIVE FIX ---
def custom_collate_fn(batch):
    """Custom collate function to handle variable size tensors."""
    # Batch is a list of dictionaries from __getitem__
    collated_batch = {}
    
    # These keys have tensors of the same size, so they can be stacked
    stackable_keys = ["input_window", "masked_input", "next_step_input", "next_step_target", "label"]
    for key in stackable_keys:
        collated_batch[key] = torch.stack([item[key] for item in batch])
        
    # These keys have variable sizes, so we keep them as a list of tensors
    variable_keys = ["mask_indices", "masked_target"]
    for key in variable_keys:
        collated_batch[key] = [item[key] for item in batch]
        
    return collated_batch

def get_dataloader(manifest_path, batch_size, num_workers=4):
    dataset = BatteryDataset(manifest_path)
    # Pass our custom collate function to the DataLoader
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, 
                      num_workers=num_workers, pin_memory=True, collate_fn=custom_collate_fn)