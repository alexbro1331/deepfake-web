import cv2
from pathlib import Path

cascade_path = Path(__file__).parent / "haarcascade_frontalface_default.xml"
print("Cascade path:", cascade_path)
print("Exists:", cascade_path.exists())

cascade = cv2.CascadeClassifier(str(cascade_path))
print("Loaded:", not cascade.empty())
