
import cv2
import os
import time
import pandas as pd
import easyocr
from ultralytics import YOLO

# Paths
VIDEO_PATH = 'demo.mp4'
MODEL_PATH = 'best.pt'  # from the reference repo
CSV_PATH = 'plates.csv'
PLATE_DIR = 'plates'
os.makedirs(PLATE_DIR, exist_ok=True)

# Load model and OCR
model = YOLO(MODEL_PATH)
reader = easyocr.Reader(['en'])

# Open video

cap = cv2.VideoCapture(VIDEO_PATH)
plate_count = 0
results = []
unique_plates = set()

# Prepare video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output.mp4', fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLOv8 license plate detection
    detections = model(frame)[0]
    detected_this_frame = 0
    for box, conf, cls in zip(detections.boxes.xyxy, detections.boxes.conf, detections.boxes.cls):
        x1, y1, x2, y2 = map(int, box)
        plate_img = frame[y1:y2, x1:x2]
        # Save plate image
        timestamp = int(time.time() * 1000)
        filename = f'{PLATE_DIR}/plate_{plate_count}_{timestamp}.jpg'
        cv2.imwrite(filename, plate_img)
        # OCR
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        ocr_results = reader.readtext(gray)
        plate_text = ''
        for result in ocr_results:
            if len(result) > 1:
                plate_text = result[1]
                break
        # Draw box and text
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, plate_text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
        # Save to results
        results.append({'timestamp': timestamp, 'filename': filename, 'number_plate': plate_text})
        plate_count += 1
        if plate_text:
            unique_plates.add(plate_text)
            detected_this_frame += 1

    # Show live counts on frame
    cv2.putText(frame, f'Vehicle Count: {plate_count}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
    cv2.putText(frame, f'Unique Plates: {len(unique_plates)}', (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,0,0), 3)

    # Write frame to output video
    out.write(frame)

cap.release()
out.release()
    # cv2.destroyAllWindows()  # Removed to avoid error in headless environments

# Save results to CSV
df = pd.DataFrame(results)
df.to_csv(CSV_PATH, index=False)

cap.release()
cv2.destroyAllWindows()
