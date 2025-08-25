import cv2
import numpy as np


class VehicleCounter:
    def __init__(self, roi_line_y, min_contour_area=500):
        self.roi_line_y = roi_line_y
        self.min_contour_area = min_contour_area
        self.vehicle_count = 0
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)
        self.detected_centroids = []

    def process_frame(self, frame):
        mask = self.bg_subtractor.apply(frame)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        new_centroids = []
        roi_bboxes = []
        for cnt in contours:
            if cv2.contourArea(cnt) > self.min_contour_area:
                x, y, w, h = cv2.boundingRect(cnt)
                cx = x + w // 2
                cy = y + h // 2
                new_centroids.append((cx, cy))
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                # Draw centroid
                cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
                # Check if crossed ROI line
                if cy > self.roi_line_y - 5 and cy < self.roi_line_y + 5:
                    if not self._is_already_counted((cx, cy)):
                        self.vehicle_count += 1
                        self.detected_centroids.append((cx, cy))
                        roi_bboxes.append((x, y, w, h))
        return frame, self.vehicle_count, roi_bboxes

    def _is_already_counted(self, centroid):
        for c in self.detected_centroids:
            if abs(c[0] - centroid[0]) < 20 and abs(c[1] - centroid[1]) < 20:
                return True
        return False
