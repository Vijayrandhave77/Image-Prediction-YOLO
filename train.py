from ultralytics import YOLO

import utils.transport
import utils.session
# Load a model
model = YOLO('yolov8n.pt')  # load a pretrained model (recommended for training)

# Train the model
if __name__ == '__main__':
    results = model.train(data='carData/data.yaml', epochs=100, imgsz=640)
