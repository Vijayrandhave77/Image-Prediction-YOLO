import argparse
from ultralytics import YOLO
import os

print("--- Detection Script Starting ---")

# Set up argument parser
parser = argparse.ArgumentParser(description='Detect cars in an image using your trained model.')
parser.add_argument('image_path', type=str, help='Path to the image file')
args = parser.parse_args()

print(f"Attempting to process image: {args.image_path}")
if not os.path.exists(args.image_path):
    print(f"ERROR: Image not found at the specified path.")
else:
    print("Image file found. Loading your trained model...")
    
    # Load your trained model
    model_path = 'runs/detect/train/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"ERROR: Trained model not found at {model_path}")
        print("Please make sure you have trained the model first.")
    else:
        try:
            model = YOLO(model_path)
            print("Your trained model loaded successfully!")
            print("Running prediction...")

            # Predict on the provided image
            results = model(args.image_path, save=True)
            
            print("\n--- Prediction finished ---")
            
            if results:
                for i, r in enumerate(results):
                    print(f"\n--- Processing result #{i+1} ---")
                    if hasattr(r, 'save_dir') and r.save_dir:
                        print(f"Results saved to: {r.save_dir}")
                        output_path = os.path.join(r.save_dir, os.path.basename(args.image_path))
                        print(f"Image with detections saved at: {output_path}")
                        print("\nNote: Your model was trained to detect cars. It will only detect cars in the image.")
                    else:
                        print("No objects were detected in the image.")
                        print("This could mean the model didn't find any cars in the image.")
            else:
                print("The model returned no results.")
                
        except Exception as e:
            print(f"An error occurred: {str(e)}")

print("\n--- Detection Script Finished ---")
