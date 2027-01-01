from ultralytics import YOLO

model = YOLO("weights/best.pt")
print(model.export(format="onnx", imgsz=640))