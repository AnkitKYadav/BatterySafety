# plot_training_log.py
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os

#from utils import load_config # Use our existing utility

def plot_log(model_name):
    workspace_dir = f"workspace/{model_name}"
    log_file = os.path.join(workspace_dir, "training_log.csv")
    
    if not os.path.exists(log_file):
        print(f"Error: Log file not found at {log_file}. Please train the model first.")
        return

    df = pd.read_csv(log_file)
    if df.empty:
        print(f"Log file '{log_file}' is empty. No data to plot.")
        return
        
    fig, ax1 = plt.subplots(figsize=(12, 6))

    color = 'tab:red'
    ax1.set_xlabel('Examples Trained')
    ax1.set_ylabel('Average Training Loss', color=color)
    ax1.plot(df['examples_trained'], df['avg_train_loss'], color=color, marker='o', linestyle='-', label='Train Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Validation Accuracy', color=color)
    # Ensure y-axis for accuracy is scaled appropriately, e.g., between 0 and 1
    ax2.set_ylim(0, 1.0)
    ax2.plot(df['examples_trained'], df['val_accuracy'], color=color, marker='x', linestyle='--', label='Val Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)

    ax3 = ax1.twinx()
    color = 'tab:green'
    #ax3.set_ylabel('Validation Loss', color=color)
    # Ensure y-axis for accuracy is scaled appropriately, e.g., between 0 and 1
    ax3.set_ylim(0, 1.0)
    ax3.plot(df['examples_trained'], df['val_loss'], color=color, marker='x', linestyle='--', label='Val Loss')
    ax3.tick_params(axis='y', labelcolor=color)

    plt.title(f'Training Metrics for {model_name}')
    fig.tight_layout()
    
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels()
    ax3.legend(lines + lines2 + lines3, labels + labels2 + labels3, loc='best')

    output_path = os.path.join(workspace_dir, 'training_plot.png')
    plt.savefig(output_path)
    print(f"Training plot saved to '{output_path}'")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training logs for a BatterySafetyProject model.")
    # --- DEFINITIVE FIX ---
    # Change argument to 'model_name' for consistency
    parser.add_argument("model_name", type=str,
                        help="The unique 'name' of the model from its config file (e.g., 'transformer_large_v1').")
    args = parser.parse_args()
    
    plot_log(args.model_name)