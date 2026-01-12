# backend/src/preprocess.py
import numpy as np
import cv2

def preprocess_face(face_bgr, size=(256,256)):
    """
    Convert OpenCV BGR image (face crop) to model input:
    - Resize
    - Convert BGR->RGB
    - Normalize to 0-1
    - Return numpy float32 array (C,H,W) for PyTorch
    """
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, size)
    arr = face_resized.astype("float32") / 255.0
    # transpose to CHW for PyTorch
    arr = np.transpose(arr, (2, 0, 1))
    return arr
