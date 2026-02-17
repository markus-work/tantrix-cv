from ultralytics import YOLO

# --- Configuration ---
SAVE_DIR = "/home/markus/repos/roboxi_3lc/runs/detect/train24"

MODEL_PATH = f"{SAVE_DIR}/weights/best.pt"
image_path = "data1/0.jpg"            # path to the image you want to test
conf_threshold = 0.001                # confidence threshold for predictions

# --- Load model ---
model = YOLO(MODEL_PATH)

# --- Run inference ---
results = model.predict(source=image_path, conf=conf_threshold, show=True)

# --- Optional: print detections ---
for r in results:
    print("\nDetected objects:")
    boxes = r.boxes
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        print(f"Class {cls_id} | Confidence {conf:.4f} | Box {xyxy}")
