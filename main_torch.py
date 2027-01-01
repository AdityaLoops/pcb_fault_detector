from fastapi import FastAPI,File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from pydantic import BaseModel
import io
import base64
import cv2
from pathlib import Path
from fastapi.staticfiles import StaticFiles

class Detection(BaseModel):
    label: str
    confidence : float
    box: list[int]
class PredictionResponse(BaseModel):
    status: str
    total_defects: int
    defect_breakdown: dict[str, int]
    detections: list[Detection]
    inference_ms : float
    annotated_image : str

app = FastAPI(title="PCB Fault Detector API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

model= YOLO("weights/best.pt")

@app.get("/health")
def health():
    return{
        "status": "online",
        "classes": list(model.names.values())
    }
    FRONTEND_DIR = Path(__file__).parent / "frontend"
    app.mount("/",StaticFiles(directory=FRONTEND_DIR, html=True), name ="frontend")

MAX_BYTES = 10 * 1024 * 1024
CONF = 0.30

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code =400, detail="Upload must be an image")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10MB")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image file")

    result = model.predict(image, conf=CONF, verbose=False)[0]
    detections=[]
    count = {}

    for box in result.boxes:
        name = model.names[int(box.cls[0])]
        x1,y1,x2,y2 = [round(v) for v in box.xyxy[0].tolist()]
        detections.append(Detection(label=name, confidence = round(float(box.conf[0]),2), box=[x1,y1,x2,y2]))
        count[name] = count.get(name, 0) + 1

    annotated = result.plot()
    ok, buffer = cv2.imencode(".jpg", annotated)
    image_b64 = base64.b64encode(buffer).decode("utf-8")


    return PredictionResponse(
        status = "Fail" if detections else "Pass",
        inference_ms = round(result.speed["inference"], 1),
        total_defects = len(detections),
        defect_breakdown = count, 
        detections = detections,
        annotated_image = "data:image/jpeg;base64," + image_b64
        )
    FRONTEND_DIR = Path(__file__).parent / "frontend"
    app.mount("/", StaticFiles(directory="FRONTEND_DIR", html = True), name="frontend")



