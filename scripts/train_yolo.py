import os
from ultralytics import YOLO
import yaml
from pathlib import Path

def setup_yolo_training(dataset_path, model_size='n'):
    """
    Setup YOLO training for NTU MDP symbols
    
    Args:
        dataset_path: Path to dataset folder containing data.yaml
        model_size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
    """
    
    print("Setting up YOLO training for NTU MDP symbols...")
    
    # Verify dataset structure
    data_yaml_path = os.path.join(dataset_path, 'data.yaml')
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"data.yaml not found at {data_yaml_path}")
    
    # Load and inspect dataset info
    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"Dataset classes: {data_config.get('names', 'Unknown')}")
    print(f"Number of classes: {data_config.get('nc', 'Unknown')}")
    
    # Initialize YOLO model
    model_name = f'yolov8{model_size}.pt'
    model = YOLO(model_name)
    
    print(f"Loaded {model_name} for training")
    
    return model, data_yaml_path

def train_yolo_model(model, data_yaml_path, epochs=100, img_size=640, batch_size=16):
    """Train YOLO model on NTU MDP dataset"""
    
    print("Starting YOLO training...")
    
    # Training parameters
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        name='ntu_mdp_yolo',
        patience=10,  # Early stopping
        save=True,
        plots=True,
        device='cpu',  # Change to 'cuda' if GPU available
    )
    
    print("Training completed!")
    print(f"Model saved to: {results.save_dir}")
    
    return results

def validate_model(model, data_yaml_path):
    """Validate trained model"""
    
    print("Validating model...")
    
    metrics = model.val(
        data=data_yaml_path,
        plots=True,
        save_json=True
    )
    
    # Print key metrics
    print(f"mAP50: {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall: {metrics.box.mr:.3f}")
    
    return metrics

if __name__ == "__main__":
    # Configuration
    DATASET_PATH = "datasets/SC2079-MDP-2024"  # Update with your path
    MODEL_SIZE = 'n'  # Start with nano for faster training
    EPOCHS = 100
    IMG_SIZE = 640
    BATCH_SIZE = 16
    
    try:
        # Setup training
        model, data_yaml_path = setup_yolo_training(DATASET_PATH, MODEL_SIZE)
        
        # Train model
        results = train_yolo_model(
            model, data_yaml_path, 
            epochs=EPOCHS, 
            img_size=IMG_SIZE, 
            batch_size=BATCH_SIZE
        )
        
        # Validate model
        metrics = validate_model(model, data_yaml_path)
        
        print("Training pipeline completed successfully!")
        
    except Exception as e:
        print(f"Error during training: {e}")