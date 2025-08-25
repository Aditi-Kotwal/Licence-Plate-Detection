from ultralytics import YOLO
import cv2
import numpy as np

class YOLODetector:
    def __init__(self, vehicle_model='yolov8n.pt', plate_model='LP-detection.pt', roi_line_y=500):
        self.vehicle_model = YOLO(vehicle_model)
        self.plate_model = YOLO(plate_model)
        self.roi_line_y = roi_line_y
        self.vehicle_count = 0
        self.tracked_ids = set()

    def detect_vehicles(self, frame):
        results = self.vehicle_model(frame)[0]
        bboxes = []
        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            label = int(cls)
            # COCO: 2=car, 5=bus, 7=truck, 3=motorcycle
            if label in [2, 3, 5, 7] and conf > 0.4:
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                bboxes.append((x1, y1, x2, y2, cx, cy))
        return bboxes

    def detect_plates(self, vehicle_img):
        results = self.plate_model(vehicle_img)[0]
        plates = []
        for box, conf in zip(results.boxes.xyxy, results.boxes.conf):
            if conf > 0.4:
                x1, y1, x2, y2 = map(int, box)
                plates.append((x1, y1, x2, y2))
        return plates

    def process_frame(self, frame):
        bboxes = self.detect_vehicles(frame)
        new_vehicles = []
        for x1, y1, x2, y2, cx, cy in bboxes:
            # Draw vehicle box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
            # Check if crossing ROI
            if self.roi_line_y - 10 < cy < self.roi_line_y + 10:
                vid = (cx, cy)
                if vid not in self.tracked_ids:
                    self.vehicle_count += 1
                    self.tracked_ids.add(vid)
                    new_vehicles.append((x1, y1, x2, y2))
        return frame, self.vehicle_count, new_vehicles
