# scripts/02_prepare_mendeley_data.py
import os
import pandas as pd
import pickle
import zipfile
from tqdm import tqdm
import numpy as np

def process_zip(zip_filename, output_dir_name, is_test=False):
    """
    Process Mendeley zip files and save as individual CSV files.
    
    Args:
        zip_filename: Name of the zip file (Train.zip or Test.zip)
        output_dir_name: Name of output directory
        is_test: If True, this is test data (no labels in metadata)
    """
    base_path = 'data/raw'
    zip_path = os.path.join(base_path, zip_filename)
    output_dir = os.path.join(base_path, output_dir_name)

    if not os.path.exists(zip_path):
        print(f"ERROR: {zip_path} not found. Please download it from Mendeley.")
        return

    if os.path.exists(output_dir):
        print(f"Directory {output_dir} already exists. Skipping preparation.")
        return

    os.makedirs(output_dir, exist_ok=True)
    
    successful_count = 0
    failed_count = 0
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        pkl_files = [f for f in zip_ref.namelist() if f.endswith('.pkl')]
        
        for file_info in tqdm(pkl_files, desc=f"Processing {zip_filename}"):
            try:
                with zip_ref.open(file_info) as f:
                    content = pickle.load(f)
                    
                    # Mendeley data structure: (numpy_array, metadata_dict)
                    if isinstance(content, tuple) and len(content) == 2:
                        data_array, metadata = content
                        
                        # Validate data array has enough columns
                        if not isinstance(data_array, np.ndarray) or data_array.shape[1] < 8:
                            failed_count += 1
                            continue
                        
                        # For Train data, extract label from metadata
                        if not is_test:
                            if 'label' in metadata:
                                label_str = metadata['label']
                                # '00' = normal, '10' = abnormal
                                label_int = 0 if label_str == '00' else 1
                            else:
                                # Skip files without labels in training data
                                failed_count += 1
                                continue
                        else:
                            # For Test data, we don't have labels yet
                            # Use -1 as placeholder (or skip if you don't need test data)
                            label_int = -1
                        
                        # Create DataFrame with proper column mapping
                        # Based on the array structure from inspection:
                        # Column 0: Voltage
                        # Column 1: Current
                        # Column 2: Temperature
                        # Column 7: Time (timestamp)
                        df = pd.DataFrame({
                            'Time[s]': data_array[:, 7],
                            'Voltage[V]': data_array[:, 0],
                            'Current[A]': data_array[:, 1],
                            'Temperature[C]': data_array[:, 2],
                            'Label': label_int
                        })
                        
                        # Extract segment identifier from filename
                        segment_name = os.path.basename(file_info).replace('.pkl', '')
                        
                        # Save as individual CSV
                        output_path = os.path.join(output_dir, f"mendeley_{segment_name}.csv")
                        df.to_csv(output_path, index=False)
                        successful_count += 1
                        
            except Exception as e:
                failed_count += 1
                if failed_count <= 5:  # Only print first 5 errors
                    print(f"\nWarning: Could not process {file_info}: {e}")
    
    print(f"\n{zip_filename} processing complete:")
    print(f"  ✓ Successfully processed: {successful_count:,} files")
    print(f"  ✗ Failed: {failed_count:,} files")

def main():
    print("="*60)
    print("PREPARING MENDELEY DATA")
    print("="*60)
    
    # Process training data (has labels)
    print("\n--- Processing Training Data ---")
    process_zip('Train.zip', 'mendeley_train_cycles', is_test=False)
    
    # Process test data (no labels)
    print("\n--- Processing Test Data ---")
    process_zip('Test.zip', 'mendeley_test_cycles', is_test=True)
    
    # Generate summary statistics
    print("\n" + "="*60)
    print("GENERATING SUMMARY STATISTICS")
    print("="*60)
    
    train_dir = 'data/raw/mendeley_train_cycles'
    test_dir = 'data/raw/mendeley_test_cycles'
    
    if os.path.exists(train_dir):
        train_files = [f for f in os.listdir(train_dir) if f.endswith('.csv')]
        print(f"\nTraining data:")
        print(f"  Total files: {len(train_files):,}")
        
        # Sample a few files to count rows and labels
        if train_files:
            sample_size = min(100, len(train_files))
            total_rows = 0
            normal_count = 0
            abnormal_count = 0
            
            for fname in train_files[:sample_size]:
                df = pd.read_csv(os.path.join(train_dir, fname))
                total_rows += len(df)
                if df['Label'].iloc[0] == 0:
                    normal_count += 1
                else:
                    abnormal_count += 1
            
            avg_rows = total_rows / sample_size
            estimated_total = int(avg_rows * len(train_files))
            
            print(f"  Estimated total rows: ~{estimated_total:,}")
            print(f"  Label distribution (from {sample_size} samples):")
            print(f"    Normal (0): {normal_count} files")
            print(f"    Abnormal (1): {abnormal_count} files")
    
    if os.path.exists(test_dir):
        test_files = [f for f in os.listdir(test_dir) if f.endswith('.csv')]
        print(f"\nTest data:")
        print(f"  Total files: {len(test_files):,}")
        print(f"  (Labels are not available for test data)")
    
    print("\n✓ Mendeley data preparation complete!")

if __name__ == '__main__':
    main()