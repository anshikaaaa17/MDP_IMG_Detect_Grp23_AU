import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from ultralytics import YOLO
import numpy as np

def comprehensive_evaluation(model_path, data_yaml_path):
    """Comprehensive evaluation of trained YOLO model"""
    
    model = YOLO(model_path)
    
    print("Running comprehensive evaluation...")
    
    # Validation metrics
    metrics = model.val(
        data=data_yaml_path,
        plots=True,
        save_json=True,
        verbose=True
    )
    
    # Extract key metrics
    results = {
        'mAP50': float(metrics.box.map50),
        'mAP50-95': float(metrics.box.map),
        'Precision': float(metrics.box.mp),
        'Recall': float(metrics.box.mr),
        'F1-Score': float(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr))
    }
    
    # Per-class metrics
    class_names = model.names
    maps_per_class = metrics.box.maps  # mAP per class
    
    print("\n=== Overall Metrics ===")
    for metric, value in results.items():
        print(f"{metric}: {value:.3f}")
    
    print("\n=== Per-Class mAP ===")
    for i, (class_id, class_name) in enumerate(class_names.items()):
        if i < len(maps_per_class):
            print(f"{class_name}: {maps_per_class[i]:.3f}")
    
    return results, metrics

def plot_training_results(runs_dir="runs/detect/ntu_mdp_yolo"):
    """Plot training curves from results.csv"""
    
    import os
    results_csv = os.path.join(runs_dir, "results.csv")
    
    if not os.path.exists(results_csv):
        print(f"Results file not found: {results_csv}")
        return
    
    # Load training results
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()  # Remove whitespace from column names
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Loss curves
    axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Train Box Loss', color='blue')
    axes[0, 0].plot(df['epoch'], df['val/box_loss'], label='Val Box Loss', color='red')
    axes[0, 0].set_title('Box Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot 2: mAP curves
    axes[0, 1].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP50', color='green')
    axes[0, 1].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP50-95', color='orange')
    axes[0, 1].set_title('mAP Metrics')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('mAP')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot 3: Precision and Recall
    axes[1, 0].plot(df['epoch'], df['metrics/precision(B)'], label='Precision', color='purple')
    axes[1, 0].plot(df['epoch'], df['metrics/recall(B)'], label='Recall', color='brown')
    axes[1, 0].set_title('Precision & Recall')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Plot 4: Learning Rate
    axes[1, 1].plot(df['epoch'], df['lr/pg0'], label='Learning Rate', color='red')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "runs/detect/ntu_mdp_yolo/weights/best.pt"
    DATA_YAML = "datasets/SC2079-MDP-2024/data.yaml"
    
    # Run evaluation
    results, metrics = comprehensive_evaluation(MODEL_PATH, DATA_YAML)
    
    # Plot training curves
    plot_training_results()
    
    print("\nEvaluation complete!")