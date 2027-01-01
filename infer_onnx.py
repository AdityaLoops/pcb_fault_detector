import time
import sys
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

INPUT_SIZE = 640

session = ort.InferenceSession("weights/best.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name


def letterbox(img, size=INPUT_SIZE):
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = round((size - new_w) / 2 - 0.1)
    pad_y = round((size - new_h) / 2 - 0.1)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def preprocess(pil_image):
    img = np.array(pil_image.convert("RGB"))
    canvas, scale, pad_x, pad_y = letterbox(img)
    x = canvas.astype(np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]
    return x, scale, pad_x, pad_y

CLASS_NAMES = ["falsecopper", "missinghole", "mousebite", "opencircuit",
               "pinhole", "scratch", "shortcircuit", "spur"]
CONF = 0.30
IOU = 0.7


def postprocess(out, scale, pad_x, pad_y, orig_w, orig_h):
    preds = out[0].T
    scores = preds[:, 4:]
    class_ids = scores.argmax(axis=1)
    confs = scores.max(axis=1)

    keep = confs > CONF
    preds, class_ids, confs = preds[keep], class_ids[keep], confs[keep]
    if len(preds) == 0:
        return []

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    offset = class_ids * 7680
    nms_boxes = np.stack([x1 + offset, y1 + offset, w, h], axis=1)
    idx = np.array(cv2.dnn.NMSBoxes(nms_boxes.tolist(), confs.tolist(), CONF, IOU)).flatten().astype(int)

    detections = []
    for i in idx:
        bx1 = int(np.clip((x1[i] - pad_x) / scale, 0, orig_w))
        by1 = int(np.clip((y1[i] - pad_y) / scale, 0, orig_h))
        bx2 = int(np.clip((x2[i] - pad_x) / scale, 0, orig_w))
        by2 = int(np.clip((y2[i] - pad_y) / scale, 0, orig_h))
        detections.append({"label": CLASS_NAMES[class_ids[i]],
                           "confidence": round(float(confs[i]), 3),
                           "box": [bx1, by1, bx2, by2]})
    return detections

if __name__ == "__main__":
    img = Image.open(sys.argv[1])
    x, scale, pad_x, pad_y = preprocess(img)
    out = session.run(None, {input_name: x})[0]
    for d in postprocess(out, scale, pad_x, pad_y, *img.size):
        print(d)

    times = []
    for _ in range(10):
        t = time.perf_counter()
        session.run(None, {input_name: x})
        times.append((time.perf_counter() - t) * 1000)
    print("avg onnx inference (ms):", round(sum(times[1:]) / len(times[1:]), 1))