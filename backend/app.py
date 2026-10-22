"""
FastAPI Server for DefectVision Studio
REST API providing real-time Explainable AI inspection & Grad-CAM overlays.
"""

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
import uvicorn
import numpy as np
import cv2
import io
import os
import base64
from PIL import Image

from backend.gradcam import GradCAMExplainer
from backend.model import DefectClassifier

app = FastAPI(
    title="DefectVision Studio API",
    description="Explainable AI Quality Inspection API with Grad-CAM Saliency Maps",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = DefectClassifier()
explainer = GradCAMExplainer()

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "engine": "DefectVision Studio XAI Engine",
        "backbone": "MobileNetV2-EdgeINT8",
        "gradcam_supported": True,
        "author": "Alfredo Ramos (@Alfredo-ctrl)"
    }

@app.post("/api/inspect")
async def inspect_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    img_np = np.array(image)

    # 1. Run classifier
    pred_res = classifier.predict(img_np)

    # 2. Compute Grad-CAM Saliency Heatmap
    explanation = explainer.synthetic_explain(img_np)

    # 3. Encode result image to base64
    annotated = explanation["annotated_image"]
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode(".jpg", annotated_bgr)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "verdict": "FAIL" if pred_res["prediction"] == "def_defectuoso" else "PASS",
        "classification": pred_res,
        "hotspot_coordinate": explanation["peak_hotspot"],
        "saliency_score": explanation["saliency_score"],
        "overlay_base64": f"data:image/jpeg;base64,{img_b64}"
    }

# Serve web frontend
if os.path.exists(WEB_DIR):
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)
