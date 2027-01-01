import sys

from ultralytics import YOLO

model = YOLO("weights/best.pt")
result = model.predict(sys.argv[1], conf=0.30, verbose=False)[0]
for box in result.boxes:
    x1, y1, x2, y2 = [round(v) for v in box.xyxy[0].tolist()]
    print({"label": model.names[int(box.cls[0])], "confidence": round(float(box.conf[0]), 3), "box": [x1, y1, x2, y2]})