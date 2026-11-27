"""
FastAPI Server for DefectVision Studio (prototype).

Clasificador por heuristica, sin modelo entrenado. API para uso local,
no un servicio de produccion.
"""

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
import numpy as np
import cv2
import io
import os
import base64
from PIL import Image

from backend.heuristic_heatmap import HeuristicHeatmap
from backend.model import DefectClassifier

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="DefectVision Studio API",
    description="Prototype inspection API: heuristic classifier, no trained model",
    version="0.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = DefectClassifier()
explainer = HeuristicHeatmap()

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "engine": "DefectVision Studio (prototype)",
        "backbone": "heuristic (no model loaded)",
        "model_loaded": False,
        "method": "luminance-variance heuristic",
        "author": "Alfredo Ramos Olivan"
    }


def validate_upload(content_type, size_bytes):
    """Devuelve el mensaje de error si el upload no sirve, o None si esta bien."""
    if not content_type or not content_type.startswith("image/"):
        return "expected an image upload (content-type image/*)"
    if size_bytes > MAX_UPLOAD_BYTES:
        return "image too large (max 10 MB)"
    return None


@app.post("/api/inspect")
async def inspect_image(file: UploadFile = File(...)):
    contents = await file.read(MAX_UPLOAD_BYTES + 1)

    error = validate_upload(file.content_type, len(contents))
    if error:
        status = 415 if "content-type" in error else 413
        raise HTTPException(status_code=status, detail=error)

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="could not decode image")
    img_np = np.array(image)

    pred_res = classifier.predict(img_np)
    explanation = explainer.heuristic_heatmap(img_np)

    annotated = explanation["annotated_image"]
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode(".jpg", annotated_bgr)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "verdict": "FAIL" if pred_res["prediction"] == "def_defectuoso" else "PASS",
        "classification": pred_res,
        "hotspot_coordinate": explanation["peak_hotspot"],
        "method": explanation["method"],
        "overlay_base64": f"data:image/jpeg;base64,{img_b64}"
    }

# Serve web frontend
if os.path.exists(WEB_DIR):
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)
