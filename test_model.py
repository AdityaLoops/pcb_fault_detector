from ultralytics import YOLO

IMAGE = "test_samples/samples/01_missing-hole_short_8_jpg.rf.59d1c99cbf34321453e37e272f4c2ded.jpg"
model = YOLO("weights/best.pt")
results = model.predict(IMAGE, conf=0.30, save=True, project="outputs", name="check")

r = results[0]
for box in r.boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(model.names[cls_id], round(conf, 2), [round(v) for v in (x1, y1, x2, y2)])

print("Speed (ms):", r.speed)

times = []
for _ in range(10):
    r = model.predict(IMAGE, conf=0.30, verbose=False)[0]
    times.append(r.speed["inference"])
print("avg inference (ms):", round(sum(times[1:]) / len(times[1:]), 1))