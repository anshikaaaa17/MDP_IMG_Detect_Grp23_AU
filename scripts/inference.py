import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path

def load_trained_model(model_path):
    """Load your trained YOLO model"""
    
    model = YOLO(model_path)
    print(f"Loaded model from {model_path}")
    
    # Print model info
    print(f"Model classes: {model.names}")
    
    return model

def detect_symbols(model, image_path, conf_threshold=0.25):
    """Detect symbols in a single image"""
    
    # Run inference
    results = model(image_path, conf=conf_threshold)
    
    # Extract predictions
    boxes = results[0].boxes
    
    if boxes is not None:
        # Get bounding boxes, scores, and class IDs
        xyxy = boxes.xyxy.cpu().numpy()  # Box coordinates
        conf = boxes.conf.cpu().numpy()  # Confidence scores
        cls = boxes.cls.cpu().numpy()    # Class IDs
        
        print(f"Found {len(boxes)} detections:")
        for i, (box, score, class_id) in enumerate(zip(xyxy, conf, cls)):
            class_name = model.names[int(class_id)]
            print(f"  {i+1}: {class_name} (confidence: {score:.2f})")
        
        return xyxy, conf, cls
    else:
        print("No detections found")
        return None, None, None

def visualize_detections(image_path, model, save_path=None):
    """Visualize detections on image"""
    
    # Load image
    image = cv2.imread(str(image_path))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Run inference
    results = model(image_path)
    
    # Plot results
    annotated_img = results[0].plot()
    
    # Convert BGR to RGB for matplotlib
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    
    # Display
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_img)
    plt.axis('off')
    plt.title('YOLO Symbol Detection Results')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def batch_inference(model, image_folder, output_folder):
    """Run inference on multiple images"""
    
    image_folder = Path(image_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(exist_ok=True)
    
    # Supported image formats
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # Find all images
    image_files = []
    for ext in image_extensions:
        image_files.extend(image_folder.glob(f'*{ext}'))
        image_files.extend(image_folder.glob(f'*{ext.upper()}'))
    
    print(f"Found {len(image_files)} images to process")
    
    results_summary = []
    
    for img_path in image_files:
        print(f"Processing: {img_path.name}")
        
        # Run detection
        xyxy, conf, cls = detect_symbols(model, str(img_path))
        
        # Save result
        if xyxy is not None:
            output_path = output_folder / f"result_{img_path.name}"
            visualize_detections(img_path, model, output_path)
            
            results_summary.append({
                'image': img_path.name,
                'detections': len(xyxy),
                'classes': [model.names[int(c)] for c in cls],
                'confidences': conf.tolist()
            })
        else:
            results_summary.append({
                'image': img_path.name,
                'detections': 0,
                'classes': [],
                'confidences': []
            })
    
    return results_summary

if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "runs/detect/ntu_mdp_yolo/weights/best.pt"  # Update with your trained model path
    TEST_IMAGE = "path/to/test/image.jpg"  # Update with test image path
    
    # Load trained model
    model = load_trained_model(MODEL_PATH)
    
    # Single image inference
    print("Running single image detection...")
    detect_symbols(model, TEST_IMAGE)
    visualize_detections(TEST_IMAGE, model)
    
    # Batch inference (optional)
    # results = batch_inference(model, "datasets/SC2079-MDP-2024/test/images", "results/predictions")