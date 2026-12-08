from pathlib import Path

import cv2
import time

camera_id = 0

dataset_name = input("face_name: ")

dataset_path = Path("dataset", dataset_name)
dataset_path.mkdir(parents=True, exist_ok=True)

def capture_face(frame, side, dataset_path: Path):
    try:
        cv2.imwrite(str(dataset_path / f"{side}.png"), frame)
        return "Success"
    except Exception as e:
        return e


cap = cv2.VideoCapture(camera_id)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    raise RuntimeError("Не удалось открыть камеру")


sides = ["front", 
         "left", 
         "right", 
         "up", 
         "down", 
         "left-up", 
         "left-down",
         "right-up",
         "right-down"]

for side in sides:
    print(side)
    time.sleep(3)

    cap.grab()
    ret, frame = cap.read()
    if not ret:
        raise ValueError("Поток прерван или кадр не был получен")

    print(capture_face(frame=frame, side=side, dataset_path=dataset_path))

print("New face dataset succesful captured")
cap.release()