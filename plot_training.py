# plot_training_log.py
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os

def plot_log(model_type):
    workspace_dir = f"workspace/{model_type}"
    log_file = os.path.join(workspace_dir, "training_log.csv")
    
    if not os.path.exists(log_file):
        print(f"Error: Log file not found at {log_file}. Please train the model first.")
        return

    df = pd.read_csv(log_file)
    
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot Training Loss on the primary y-axis (left)
    color = 'tab:red'
    ax1.set_xlabel('Examples Trained')
    ax1.set_ylabel('Average Training Loss', color=color)
    ax1.plot(df['examples_trained'], df['avg_train_loss'], color=color, marker='o', linestyle='-', label='Train Loss')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.6)

    # Create a second y-axis for Validation Accuracy (right)
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Validation Accuracy', color=color)
    ax2.plot(df['examples_trained'], df['val_accuracy'], color=color, marker='x', linestyle='--', label='Val Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)

    # Add titles and legends
    plt.title(f'Training and Validation Metrics for {model_type.upper()}')
    fig.tight_layout()
    
    # Combine legends from both axes
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='best')

    # Save the figure
    output_path = os.path.join(workspace_dir, 'training_plot.png')
    plt.savefig(output_path)
    print(f"Training plot saved to '{output_path}'")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training logs for a BatterySafetyProject model.")
    parser.add_argument("--model_type", type=str, required=True, 
                        choices=["transformer", "lstm", "rnn", "mlp", "random_forest", "knn"],
                        help="The model whose logs you want to plot.")
    args = parser.parse_args()
    
    plot_log(args.model_type)