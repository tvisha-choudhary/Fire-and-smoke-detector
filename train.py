# Import the YOLO "brain" tool
from ultralytics import YOLO

# 1. Load a "blank" detection brain. 
# It will download 'yolov8n.pt' automatically.
model = YOLO('yolov8n.pt') 

# Print some messages for you
print("--- Starting to train the 'Super-Brain'... ---")
print("This will use your new 4,783 image 'Super-Album'.")
print("This will take a VERY long time (maybe 1-2 hours or more).")
print("Please plug in your laptop and set its sleep settings to 'Never'.")
print("--------------------------------------------------")

# 2. Start the training!
results = model.train(
    
    # This is the "address" to your data's instruction file.
    # This is the MOST IMPORTANT line we changed.
    data='fire-smoke.v1i.yolov8/data.yaml', 
    
    # We'll study the "album" 100 times to get really smart.
    epochs=100,     
    
    # This is the size your friend recommended (640x640).
    imgsz=640,
    
    # This tells it to use your main computer chip (CPU), not a special graphics card.
    device='cpu'   
)

# 3. When it's all done, print a success message!
print("--- !!! TRAINING FINISHED !!! ---")
print("Your new 'Super-Brain' is ready!")
print("It is saved in the folder: 'runs/detect/train/weights/best.pt'")