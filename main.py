import cv2
import serial
import math
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisualRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisualRunningMode.IMAGE,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)

ser = serial.Serial('COM7', 115200)
time.sleep(2)

def calculate_angle(tip, pip):
    return math.degrees(math.atan2(tip.y - pip.y, tip.x - pip.x))

cap = cv2.VideoCapture(0)

while True:
    ret, img = cap.read()
    if not ret:
        break

    img = cv2.flip(img, 1)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(mp.ImageFormat.SRGB, rgb)

    result = detector.detect(mp_image)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        h, w, _ = img.shape

        # Draw landmarks
        lm_list = []
        for lm in hand:
            x, y = int(lm.x * w), int(lm.y * h)
            lm_list.append((x, y))
            cv2.circle(img, (x, y), 5, (0, 0, 255), cv2.FILLED)

        # Draw connections
        HAND_CONNECTIONS = [
            (0,1),(1,2),(2,3),(3,4),
            (0,5),(5,9),(9,13),(13,17),(17,0),
            (5,6),(6,7),(7,8),
            (9,10),(10,11),(11,12),
            (13,14),(14,15),(15,16),
            (17,18),(18,19),(19,20)
        ]

        for start, end in HAND_CONNECTIONS:
            cv2.line(img, lm_list[start], lm_list[end], (0,255,0), 2)

        # Finger landmark pairs (PIP, TIP)
        fingers = {
        "thumb": (3, 4),
        "index": (6, 8),
        "middle": (10, 12),
        "ring": (14, 16),
        "pinky": (18, 20)
        }
        angles = []

        for finger, (pip_id, tip_id) in fingers.items():
            pip = hand[pip_id]
            tip = hand[tip_id]

            angle = calculate_angle(tip, pip)

            servo_angle = int(angle + 90)
            servo_angle = max(0, min(180, servo_angle))

            angles.append(servo_angle)

        # Send all 5 servo angles
        data = f"{angles[0]},{angles[1]},{angles[2]},{angles[3]},{angles[4]}\n"
        ser.write(data.encode())

        print("Servos:", data)


        cv2.putText(img, f"Angle: {servo_angle}", (50,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Servo Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()