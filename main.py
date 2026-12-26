from fastapi import FastAPI,File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import io

app = FastAPI(title="PCB Fault Detector API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

model= YOLO("weights/best.pt")

@app.get("/health")
def health():
    return{
        "status": "online",
        "classes": list(model.names.values())
    }

MAX_BYTES = 10 * 1024 * 1024
CONF = 0.30

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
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
        detections.append({"class": name, "confidence": round(float(box.conf[0]),3), "box": [x1,y1, x2, y2]})
        count[name] = count.get(name, 0) + 1

    result.save(filename = "last_result.jpg")


    return {
        "total_defects": len(detections),
        "defect_breakdown": count,
        "detections": detections
    }



