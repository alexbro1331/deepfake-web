import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware  
from src.inference import analyze_image
from pathlib import Path
import shutil
import os

app = FastAPI(title="Deepfake Detector API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...), heatmap: bool = False):
    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Run inference
        result = analyze_image(str(file_path), heatmap=heatmap)
    except Exception as e:
        result = {"error": str(e)}

    # Cleanup
    try:
        os.remove(file_path)
    except Exception:
        pass

    return JSONResponse(result)
# backend/app.py (Add this part)
from src.inference import analyze_video_frames # <--- Import the new function

@app.post("/predict_video")
async def predict_video(file: UploadFile = File(...)):
    # 1. Save Video Temporarily
    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # 2. Run the new Video Analysis logic
        result = analyze_video_frames(str(file_path), frames_per_second=1)
    except Exception as e:
        result = {"error": str(e)}

    # 3. Cleanup
    try:
        os.remove(file_path)
    except Exception:
        pass

    return JSONResponse(result)

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)