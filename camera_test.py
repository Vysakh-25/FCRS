
import cv2

# 1. Open the laptop camera
cap = cv2.VideoCapture(0)

# 2. Check whether the camera opened
if not cap.isOpened():
    print("Error: Could not access the camera")
    exit()

print("Camera started! Press Q to quit.")

# 3. Capture frames continuously
while True:

    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame")
        break

    # 4. Display the captured frame
    cv2.imshow("FCRS - Camera Test", frame)

    # 5. Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 6. Release camera resources
cap.release()
cv2.destroyAllWindows()
