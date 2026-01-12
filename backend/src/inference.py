# backend/src/inference.py
import cv2
import numpy as np
from .face_detector import detect_faces_bboxes, crop_face
from .model_loader import load_model
from typing import Dict, Any

# Load the AI Model once
MODEL = load_model(device="cpu")

def _predict_single_frame(img: np.ndarray, heatmap: bool = False) -> Dict[str, Any]:
    """Internal helper to predict a single loaded image array."""
    # 1. Detect Faces
    bboxes = detect_faces_bboxes(img)
    if len(bboxes) == 0:
        return {"num_faces": 0, "detections": [], "final_result": "No Face"}

    # 2. Collect Face Crops
    face_crops = [crop_face(img, bbox) for bbox in bboxes]

    # 3. Predict
    try:
        fake_probs = MODEL.predict(face_crops)
    except Exception as e:
        return {"error": str(e)}

    # 4. Format Results
    detections = []
    for i, bbox in enumerate(bboxes):
        fake_prob = fake_probs[i]
        detections.append({
            "face_id": i,
            "bbox": [int(v) for v in bbox],
            "fake_prob": round(fake_prob, 4),
            "real_prob": round(1.0 - fake_prob, 4),
            "label": "Deepfake" if fake_prob > 0.5 else "Real"
        })

    avg_fake = float(np.mean(fake_probs))
    final_verdict = "Deepfake" if avg_fake > 0.4 else "Real"

    return {
        "num_faces": len(detections),
        "detections": detections,
        "avg_fake_prob": round(avg_fake, 4),
        "final_result": final_verdict
    }

def analyze_image(image_path: str, heatmap: bool = False) -> Dict[str, Any]:
    """Main function for Image Uploads"""
    img = cv2.imread(image_path)
    if img is None:
        return {"error": "cannot read image"}
    return _predict_single_frame(img, heatmap)

def analyze_video_frames(video_path: str, frames_per_second: int = 1) -> Dict[str, Any]:
    """New function for Video Uploads"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: return {"error": "Could not read video metadata"}
    
    frame_interval = int(fps) // frames_per_second
    if frame_interval == 0: frame_interval = 1 # Safety check

    frame_count = 0
    analyzed_frames = []
    fake_frame_count = 0
    total_analyzed = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Process only every Nth frame (e.g., once per second)
        if frame_count % frame_interval == 0:
            result = _predict_single_frame(frame)
            
            # Only count frames where faces were actually found
            if result.get("num_faces", 0) > 0:
                total_analyzed += 1
                # If the frame is flagged as Deepfake
                if result["final_result"] == "Deepfake":
                    fake_frame_count += 1
                
                # Store simple stats for this frame
                analyzed_frames.append({
                    "frame_time_sec": round(frame_count / fps, 1),
                    "verdict": result["final_result"],
                    "confidence": result["avg_fake_prob"]
                })

        frame_count += 1
        if total_analyzed >= 20: break 

    cap.release()

    if total_analyzed == 0:
        return {"error": "No faces detected in video"}

    # Aggregate Results
    fake_percentage = (fake_frame_count / total_analyzed) * 100
    final_verdict = "Deepfake" if fake_percentage > 40 else "Real"

    return {
        "type": "video_report",
        "total_frames_analyzed": total_analyzed,
        "fake_frames_detected": fake_frame_count,
        "fake_percentage": round(fake_percentage, 1),
        "final_verdict": final_verdict,
        "frame_details": analyzed_frames
    }