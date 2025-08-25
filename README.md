# License Plate Detection and Recognition

![Project Banner](plates/sample_plate.jpg)

## Overview
This project performs real-time vehicle license plate detection and recognition from video files using YOLOv8 and EasyOCR. It detects license plates in each frame, recognizes the plate numbers, overlays results on the video, and saves the output video and results to disk.

- **Detection Model:** YOLOv8 (custom-trained, `best.pt`)
- **OCR Engine:** EasyOCR
- **Input:** Video file (e.g., `demo.mp4`)
- **Output:**
  - Processed video with bounding boxes and recognized plate numbers (`output.mp4`)
  - Cropped plate images (`plates/` directory)
  - CSV file with recognized plate numbers and timestamps (`plates.csv`)

---

## Features
- Detects license plates in each video frame using YOLOv8
- Recognizes text on plates using EasyOCR
- Draws bounding boxes and recognized text on video frames
- Saves processed video with overlays
- Stores cropped plate images
- Logs recognized plates and timestamps to CSV

---

## Project Structure
```
License_Plate_Detection/
├── main.py                # Main script
├── best.pt                # YOLOv8 custom model
├── demo.mp4               # Input video file
├── output.mp4             # Output video with overlays
├── plates.csv             # CSV log of recognized plates
├── plates/                # Directory of cropped plate images
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## Setup Instructions
1. **Clone the repository:**
   ```bash
   git clone https://github.com/Aditi-Kotwal/Licence-Plate-Detection.git
   cd Licence-Plate-Detection
   ```
2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Linux/Mac:
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Download or place your YOLOv8 model as `best.pt` in the project root.**
5. **Place your input video as `demo.mp4` in the project root.**
6. **Run the main script:**
   ```bash
   python main.py
   ```

---

## Example Output
### Detected Plates (CSV)
```
Timestamp,PlateNumber,ImagePath
2025-08-25 12:34:56,AB12CD3456,plates/plate_1.jpg
2025-08-25 12:35:01,XY98ZT7654,plates/plate_2.jpg
```

### Output Video
Below is a sample frame from the output video:

![Sample Output Frame](plates/sample_plate.jpg)

> The full processed video is saved as `output.mp4` in the project root.

---

## Sample Plate Images
![Sample Plate 1](plates/sample_plate.jpg)

---

## Notes
- The script is designed for environments without OpenCV GUI support. All results are saved to disk.
- For best results, use a high-quality YOLOv8 model trained on license plate data.
- The `plates/` directory will contain cropped images of detected plates for each recognition event.

---

## References
- [YOLOv8 by Ultralytics](https://github.com/ultralytics/ultralytics)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)

---

## License
This project is licensed under the MIT License.
