import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = "models/pose_landmarker_lite.task"
basic_options = python.BaseOptions(model_asset_path = model_path)
options = vision.PoseLandmarkerOptions(base_options = basic_options, running_mode = vision.RunningMode.VIDEO)
detector = vision.PoseLandmark.create_from_options(options)
