import base64
import io
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from detector import CLASS_NAMES, annotate, detect

MAX_BYTES = 10 * 1024 * 1024


class Detection(BaseModel):
    label: str
    confidence: float
    box: list[int]


class PredictResponse(BaseModel):
    status: str
    total_defects: int
    defect_breakdown: dict[str, int]
    detections: list[Detection]
    inference_ms: float
    annotated_image: str


app = FastAPI(title="PCB Defect Inspection API")


@app.get("/health")
def health():
    return {"status": "online", "classes": CLASS_NAMES}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload must be an image.")

    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")

    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid image.")

    detections, inference_ms = detect(image)

    counts = {}
    for d in detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1

    ok, buffer = cv2.imencode(".jpg", annotate(image, detections))
    image_b64 = base64.b64encode(buffer).decode("utf-8")

    return PredictResponse(
        status="FAIL" if detections else "PASS",
        total_defects=len(detections),
        defect_breakdown=counts,
        detections=[Detection(**d) for d in detections],
        inference_ms=round(inference_ms, 1),
        annotated_image="data:image/jpeg;base64," + image_b64,
    )


FRONTEND_DIR = Path(__file__).parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")