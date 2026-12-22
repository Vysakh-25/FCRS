import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = "models/pose_landmarker_lite.task"
basic_options = python.BaseOptions(model_asset_path = model_path)
options = vision.PoseLandmarkerOptions(base_options = basic_options, running_mode = vision.RunningMode.VIDEO)
detector = vision.PoseLandmark.create_from_options(options)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: could not access the camera")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: could not read frame")
        break

    rgb_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    