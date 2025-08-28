#!/usr/bin/env python3
"""
NTU MDP Week 3 - YOLO Object Detection v2.5
Complete training pipeline with error handling and validation
"""

import os
import sys
import yaml
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt

def validate_environment():
    """Validate that all required packages are available"""
    try:
        from ultralytics import YOLO
        import torch
        print("Environment validation passed")
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        return True
    except ImportError as e:
        print(f"Environment validation failed: {e}")
        return False

def validate_dataset(dataset_path):
    """Validate dataset structure and contents"""
    data_yaml = os.path.join(dataset_path, 'data.yaml')
    
    if not os.path.exists(data_yaml):
        print(f"Error: data.yaml not found at {data_yaml}")
        return False
    
    # Check required folders
    required_folders = ['train/images', 'train/labels', 'valid/images', 'valid/labels']
    for folder in required_folders:
        folder_path = os.path.join(dataset_path, folder)
        if not os.path.exists(folder_path):
            print(f"Warning: {folder} not found at {folder_path}")
    
    # Load and display dataset info
    try:
        with open(data_yaml, 'r') as f:
            data_config = yaml.safe_load(f)
        
        print(f"Dataset validation passed")
        print(f"Classes: {data_config.get('names', 'Unknown')}")
        print(f"Number of classes: {data_config.get('nc', 'Unknown')}")
        
        return True
    except Exception as e:
        print(f"Error reading data.yaml: {e}")
        return False

def count_dataset_samples(dataset_path):
    """Count images in each split"""
    splits = ['train', 'valid', 'test']
    for split in splits:
        images_path = os.path.join(dataset_path, split, 'images')
        if os.path.exists(images_path):
            image_count = len([f for f in os.listdir(images_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"{split.capitalize()}: {image_count} images")

def train_yolo_model(dataset_path, model_size='n', epochs=50, batch_size=16):
    """Train YOLO model with comprehensive logging"""
    
    print(f"Starting YOLO training with:")
    print(f"  Model size: YOLOv8{model_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    
    # Initialize model
    model_name = f'yolov8{model_size}.pt'
    model = YOLO(model_name)
    
    # Training configuration
    data_yaml = os.path.join(dataset_path, 'data.yaml')
    
    # Train model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=batch_size,
        name='ntu_mdp_symbols_v25',
        patience=10,
        save=True,
        plots=True,
        device='cpu',  # Change to 'cuda' if GPU available
        verbose=True,
        val=True,
        cache=False  # Disable cache to avoid memory issues
    )
    
    return model, results

def evaluate_model_performance(model, dataset_path):
    """Comprehensive model evaluation"""
    
    print("Running model evaluation...")
    
    data_yaml = os.path.join(dataset_path, 'data.yaml')
    
    # Validation
    metrics = model.val(
        data=data_yaml,
        plots=True,
        save_json=True
    )
    
    # Extract key metrics
    results = {
        'mAP50': float(metrics.box.map50),
        'mAP50-95': float(metrics.box.map),
        'Precision': float(metrics.box.mp),
        'Recall': float(metrics.box.mr)
    }
    
    print("\n=== Model Performance ===")
    for metric, value in results.items():
        print(f"{metric}: {value:.3f}")
    
    # Success criteria
    if results['mAP50'] > 0.7:
        print("SUCCESS: Target mAP50 > 0.7 achieved!")
    elif results['mAP50'] > 0.5:
        print("GOOD: mAP50 > 0.5 achieved. Consider more training.")
    else:
        print("NEEDS IMPROVEMENT: Consider longer training or larger model.")
    
    return results

def test_model_inference(model, test_image_path=None):
    """Test model on a sample image"""
    
    if test_image_path and os.path.exists(test_image_path):
        results = model(test_image_path)
        print(f"Inference test completed on {test_image_path}")
        return results
    else:
        print("No test image provided for inference test")
        return None

def create_training_summary(results, model_performance, dataset_path):
    """Create a comprehensive training summary"""
    
    summary = f"""
=== NTU MDP Week 3 - YOLO Training Summary ===

Dataset: {dataset_path}
Training completed: {results.save_dir}

Performance Metrics:
- mAP50: {model_performance['mAP50']:.3f}
- mAP50-95: {model_performance['mAP50-95']:.3f}  
- Precision: {model_performance['Precision']:.3f}
- Recall: {model_performance['Recall']:.3f}

Model Files:
- Best weights: {results.save_dir}/weights/best.pt
- Last weights: {results.save_dir}/weights/last.pt
- Training plots: {results.save_dir}

Next Steps:
1. Use best.pt for inference
2. Test on validation images
3. Deploy for symbol detection

Success Criteria:
{'✓ PASSED' if model_performance['mAP50'] > 0.7 else '✗ NEEDS IMPROVEMENT'}: mAP50 target (>0.7)
"""
    
    print(summary)
    
    # Save summary to file
    with open('results/training_summary.txt', 'w') as f:
        f.write(summary)

def main():
    print("=== NTU MDP Week 3 - YOLO Object Detection v2.5 ===\n")
    
    # Configuration
    DATASET_PATH = "datasets/SC2079 MDP 2024.v8i.yolov8"  # Updated to match actual folder name
    MODEL_SIZE = 'n'  # Options: n, s, m, l, x (nano to extra-large)
    EPOCHS = 25       # Reduced for initial testing
    BATCH_SIZE = 8    # Reduced for CPU training
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Step 1: Environment validation
    print("1. Validating environment...")
    if not validate_environment():
        print("Environment validation failed. Please check installations.")
        return
    
    # Step 2: Dataset validation
    print(f"\n2. Validating dataset at {DATASET_PATH}...")
    if not validate_dataset(DATASET_PATH):
        print("Dataset validation failed. Please check dataset structure.")
        print("\nRequired structure:")
        print("datasets/SC2079-MDP-2024/")
        print("├── train/images/ and train/labels/")
        print("├── valid/images/ and valid/labels/")  
        print("├── test/images/ and test/labels/")
        print("└── data.yaml")
        return
    
    # Step 3: Count dataset samples
    print(f"\n3. Dataset statistics:")
    count_dataset_samples(DATASET_PATH)
    
    # Step 4: Train model
    print(f"\n4. Training YOLO model...")
    try:
        model, results = train_yolo_model(
            DATASET_PATH, MODEL_SIZE, EPOCHS, BATCH_SIZE
        )
        print(f"Training completed successfully!")
    except Exception as e:
        print(f"Training failed: {e}")
        return
    
    # Step 5: Evaluate performance
    print(f"\n5. Evaluating model performance...")
    try:
        model_performance = evaluate_model_performance(model, DATASET_PATH)
    except Exception as e:
        print(f"Evaluation failed: {e}")
        return
    
    # Step 6: Test inference
    print(f"\n6. Testing model inference...")
    test_model_inference(model)
    
    # Step 7: Create summary
    print(f"\n7. Generating training summary...")
    create_training_summary(results, model_performance, DATASET_PATH)
    
    print(f"\n=== Training Pipeline Complete ===")
    print(f"Best model saved to: {results.save_dir}/weights/best.pt")
    print(f"Use this model for symbol detection in your MDP project!")

if __name__ == "__main__":
    main()