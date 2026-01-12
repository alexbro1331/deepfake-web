# backend/src/explain.py
import cv2, numpy as np
from pathlib import Path

OUT_DIR = Path("explain_output")
OUT_DIR.mkdir(exist_ok=True)

def generate_heatmap_for_face(image_bgr, bbox, model):
    """
    Very simple 'fake' heatmap generator for demo.
    Replace with Grad-CAM if you have a real convolutional model.
    Saves overlay to explain_output/heatmap_{i}.png and returns path.
    """
    x,y,w,h = bbox
    face = image_bgr[y:y+h, x:x+w]
    heat = np.mean(face, axis=2)  # grayscale pattern
    heat_norm = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
    heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(cv2.resize(heat_color, (w,h)), 0.6, face, 0.4, 0)
    out_path = OUT_DIR / f"heatmap_{x}_{y}.png"
    cv2.imwrite(str(out_path), overlay)
    return str(out_path)
