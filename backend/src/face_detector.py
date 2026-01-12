# backend/src/face_detector.py
import cv2
from typing import List, Tuple
import numpy as np
from pathlib import Path

CASCADE_PATH = Path(__file__).parent / "haarcascade_frontalface_default.xml"


def detect_faces_bboxes(image_bgr: np.ndarray, scaleFactor=1.1, minNeighbors=4) -> List[Tuple[int,int,int,int]]:
    """
    Return list of bounding boxes (x, y, w, h) for faces.
    Input: image in BGR (OpenCV) format.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
    faces = cascade.detectMultiScale(gray, scaleFactor=scaleFactor, minNeighbors=minNeighbors)
    return faces.tolist() if len(faces) else []

def crop_face(image_bgr: np.ndarray, bbox) -> np.ndarray:
    x, y, w, h = bbox
    return image_bgr[y:y+h, x:x+w]
