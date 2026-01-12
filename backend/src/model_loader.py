import torch
from transformers import AutoModelForImageClassification, AutoImageProcessor
from PIL import Image
import numpy as np

MODEL_NAME = "dima806/deepfake_vs_real_image_detection"

class RealModelWrapper:
    def __init__(self, device="cpu"):
        print(f"Loading Deepfake Model: {MODEL_NAME}...")
        self.device = device
        self.model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
        self.processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()
        print("Model loaded successfully!")

    def predict(self, face_crops_bgr: list):
        """
        Input: List of numpy images (BGR format from OpenCV)
        Output: List of fake probabilities (0.0 to 1.0)
        """
        if not face_crops_bgr:
            return []

        
        pil_images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in face_crops_bgr]
        
        
        inputs = self.processor(images=pil_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

       
        fake_scores = []
        for prob in probs:
        
            fake_score = float(prob[1]) 
            fake_scores.append(fake_score)
            
        return fake_scores

import cv2 
def load_model(device="cpu"):
    return RealModelWrapper(device=device)