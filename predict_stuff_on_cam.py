from ultralytics import YOLO
import cv2
import numpy as np

# --- Configuration ---
SAVE_DIR = "/home/markus/repos/roboxi_3lc/runs/detect/train24"

MODEL_PATH = f"{SAVE_DIR}/weights/best.pt"
conf_threshold = 0.001                # confidence threshold for predictions
iou_threshold = 0.45                  # IoU threshold for NMS

# --- Load model ---
model = YOLO(MODEL_PATH)

label_value_map = {
              "1.0": {
                "internal_name": "YYBRBR"
              },
              "2.0": {
                "internal_name": "YYBRRB"
              },
              "3.0": {
                "internal_name": "RRBBYY"
              },
              "4.0": {
                "internal_name": "YRBRYB"
              },
              "5.0": {
                "internal_name": "YYRBBR"
              },
              "6.0": {
                "internal_name": "RBYBRY"
              },
              "7.0": {
                "internal_name": "BBYRYR"
              },
              "8.0": {
                "internal_name": "BBRYRY"
              },
              "9.0": {
                "internal_name": "YBRBYR"
              },
              "10.0": {
                "internal_name": "YYRBRB"
              },
              "11.0": {
                "internal_name": "RRBYBY"
              },
              "12.0": {
                "internal_name": "RRYBYB"
              },
              "13.0": {
                "internal_name": "BBYRRY"
              },
              "14.0": {
                "internal_name": "YYBBRR"
              },
              "15.0": {
                "internal_name": "GGRYYR"
              },
              "16.0": {
                "internal_name": "GGYRRY"
              },
              "17.0": {
                "internal_name": "YYGRGR"
              },
              "18.0": {
                "internal_name": "YYRGRG"
              },
              "19.0": {
                "internal_name": "RRGYGY"
              },
              "20.0": {
                "internal_name": "RRYGYG"
              },
              "21.0": {
                "internal_name": "GGRRYY"
              },
              "22.0": {
                "internal_name": "YYGRRG"
              },
              "23.0": {
                "internal_name": "GYYRRG"
              },
              "24.0": {
                "internal_name": "GGBRRB"
              },
              "25.0": {
                "internal_name": "GGRRBB"
              },
              "26.0": {
                "internal_name": "BBGRRG"
              },
              "27.0": {
                "internal_name": "RRBGBG"
              },
              "28.0": {
                "internal_name": "GGBBRR"
              },
              "29.0": {
                "internal_name": "RRGBGB"
              },
              "30.0": {
                "internal_name": "GGRBBR"
              },
              "31.0": {
                "internal_name": "GGRYRY"
              },
              "32.0": {
                "internal_name": "RYGYRG"
              },
              "33.0": {
                "internal_name": "GGYRYR"
              },
              "34.0": {
                "internal_name": "GYRYGR"
              },
              "35.0": {
                "internal_name": "GRYRGY"
              },
              "36.0": {
                "internal_name": "GGRBRB"
              },
              "37.0": {
                "internal_name": "BBGRGR"
              },
              "38.0": {
                "internal_name": "BBRGRG"
              },
              "39.0": {
                "internal_name": "RBGBRG"
              },
              "40.0": {
                "internal_name": "RGBGRB"
              },
              "41.0": {
                "internal_name": "GGBRBR"
              },
              "42.0": {
                "internal_name": "BGRGBR"
              },
              "43.0": {
                "internal_name": "GGBBYY"
              },
              "44.0": {
                "internal_name": "BGYGBY"
              },
              "45.0": {
                "internal_name": "GGYYBB"
              },
              "46.0": {
                "internal_name": "GGBYBY"
              },
              "47.0": {
                "internal_name": "GGYBBY"
              },
              "48.0": {
                "internal_name": "GGBYYB"
              },
              "49.0": {
                "internal_name": "YYGBBG"
              },
              "50.0": {
                "internal_name": "YGBGYB"
              },
              "51.0": {
                "internal_name": "BYGYBG"
              },
              "52.0": {
                "internal_name": "GGYBYB"
              },
              "53.0": {
                "internal_name": "YYGBGB"
              },
              "54.0": {
                "internal_name": "YYBGBG"
              },
              "55.0": {
                "internal_name": "BBGYGY"
              },
              "56.0": {
                "internal_name": "BBYGYG"
              }
            }



# list all available webcams
def list_webcams(max_cams=5):
    available_cams = []
    for i in range(max_cams):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available_cams.append(i)
            cap.release()
    return available_cams

print("Available webcams:", list_webcams())

# --- Initialize webcam ---
cap = cv2.VideoCapture(4)  # 0 is usually the default webcam

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Press 'q' to quit")

# --- Main loop ---
while True:
    # Capture frame from webcam
    ret, frame = cap.read()
    
    if not ret:
        print("Error: Could not read frame")
        break
    
    # --- Run inference ---
    results = model.predict(source=frame, conf=conf_threshold, show=False)
    
    # --- Filter out class 0 and apply NMS ---
    for r in results:
        boxes = r.boxes
        if boxes is not None and len(boxes) > 0:
            # Collect boxes, confidences, and class ids, ignoring class 0
            bboxes = []
            confidences = []
            class_ids = []
            
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                
                # Skip class 0
                if cls_id == 0:
                    continue
                    
                bboxes.append(xyxy)
                confidences.append(conf)
                class_ids.append(cls_id)
            
            # Apply NMS if we have any valid detections
            if bboxes:
                indices = cv2.dnn.NMSBoxes(bboxes, confidences, conf_threshold, iou_threshold)
                
                # Draw filtered detections
                if len(indices) > 0:
                    for i in indices:
                        # Handle different OpenCV versions
                        idx = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
                        
                        xyxy = bboxes[idx]
                        cls_id = class_ids[idx]
                        conf = confidences[idx]
                        
                        # Get internal name from label_value_map
                        cls_key = str(float(cls_id))
                        internal_name = label_value_map.get(cls_key, {}).get("internal_name", f"Unknown_{cls_id}")
                        
                        # Draw bounding box
                        x1, y1, x2, y2 = map(int, xyxy)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Draw label with internal name
                        label = f"{internal_name}: {conf:.2f}"
                        cv2.putText(frame, label, (x1, y1 - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        
                        print(f"Class {cls_id} ({internal_name}) | Confidence {conf:.4f} | Box {xyxy}")
    
    # Display the frame
    cv2.imshow('YOLO Webcam Detection', frame)
    
    # Break loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
