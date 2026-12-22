import cv2
import mediapipe as mp
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = "models/pose_landmarker_lite.task"
basic_options = python.BaseOptions(model_asset_path = model_path)
options = vision.PoseLandmarkerOptions(base_options = basic_options, running_mode = vision.RunningMode.VIDEO)
detector = vision.PoseLandmarker.create_from_options(options)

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
    
    mp_image = mp.Image(image_format= mp.ImageFormat.SRGB, data= rgb_frame)
    timestamp_ms = time.monotonic_ns() // 1_000_000
    result = detector.detect_for_video(mp_image,timestamp_ms)

    if result.pose_landmarks:
        h,w,_ = frame.shape

        for landmark in result.pose_landmarks[0]:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame,(x,y),5,(0,255,0),-1)

    cv2.imshow("FCRS - Pose Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()