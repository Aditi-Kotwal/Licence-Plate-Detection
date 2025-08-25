import cv2
import pytesseract
import pandas as pd
import os
from datetime import datetime

class PlateOCR:
    def __init__(self, csv_path='plates.csv'):
        self.csv_path = csv_path
        # Create CSV file with headers if it doesn't exist
        if not os.path.exists(self.csv_path):
            df = pd.DataFrame(columns=['timestamp', 'filename', 'number_plate'])
            df.to_csv(self.csv_path, index=False)

    def extract_and_store(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return None
        # Preprocess image for better OCR
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        # OCR
        text = pytesseract.image_to_string(thresh, config='--psm 8')
        text = text.strip().replace('\n', '').replace(' ', '')
        # Store in CSV
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        df = pd.DataFrame([[now, os.path.basename(image_path), text]], columns=['timestamp', 'filename', 'number_plate'])
        df.to_csv(self.csv_path, mode='a', header=False, index=False)
        return text
