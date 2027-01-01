import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

INPUT_SIZE = 640
CLASS_NAMES = ["falsecopper", "missinghole", "mousebite", "opencircuit",
               "pinhole", "scratch", "shortcircuit", "spur"]
CONF = 0.30
IOU = 0.7
MAX_OUT = 1280
COLORS = [(60, 76, 231), (60, 154, 255), (113, 204, 46), (219, 152, 52),
          (182, 89, 155), (15, 196, 241), (34, 126, 230), (166, 166, 127)]

MODEL_PATH = Path(__file__).parent / "weights" / "best.onnx"
session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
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
        bx1 = int(round(float(np.clip((x1[i] - pad_x) / scale, 0, orig_w))))
        by1 = int(round(float(np.clip((y1[i] - pad_y) / scale, 0, orig_h))))
        bx2 = int(round(float(np.clip((x2[i] - pad_x) / scale, 0, orig_w))))
        by2 = int(round(float(np.clip((y2[i] - pad_y) / scale, 0, orig_h))))
        detections.append({"label": CLASS_NAMES[class_ids[i]],
                           "confidence": round(float(confs[i]), 3),
                           "box": [bx1, by1, bx2, by2]})
    return detections


def detect(pil_image):
    x, scale, pad_x, pad_y = preprocess(pil_image)
    start = time.perf_counter()
    out = session.run(None, {input_name: x})[0]
    inference_ms = (time.perf_counter() - start) * 1000
    width, height = pil_image.size
    return postprocess(out, scale, pad_x, pad_y, width, height), inference_ms


def annotate(pil_image, detections):
    img = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    thick = max(2, round(max(h, w) / 400))
    text_thick = max(1, thick // 2)
    font_scale = max(0.5, max(h, w) / 1400)
    for d in detections:
        color = COLORS[CLASS_NAMES.index(d["label"])]
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        text = f'{d["label"]} {d["confidence"]:.2f}'
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thick)
        ty = max(y1, th + base + 2)
        cv2.rectangle(img, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
        cv2.putText(img, text, (x1 + 2, ty - base - 1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), text_thick, cv2.LINE_AA)
    if max(h, w) > MAX_OUT:
        s = MAX_OUT / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img