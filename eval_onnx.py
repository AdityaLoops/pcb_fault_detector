import glob
import os
import sys
import time

import numpy as np
from PIL import Image

import detector

detector.CONF = 0.001
DATA = sys.argv[1]
IOUS = np.linspace(0.5, 0.95, 10)
NC = len(detector.CLASS_NAMES)


def load_gt(label_path, w, h):
    boxes, classes = [], []
    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) != 5:
                    continue
                c = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                classes.append(c)
    return np.array(boxes, dtype=float).reshape(-1, 4), np.array(classes, dtype=int)


def iou_matrix(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


scores = [[] for _ in range(NC)]
hits = [[] for _ in range(NC)]
n_gt = np.zeros(NC, dtype=int)

images = sorted(glob.glob(os.path.join(DATA, "test", "images", "*.*")))
start = time.time()
for k, path in enumerate(images):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    name = os.path.splitext(os.path.basename(path))[0] + ".txt"
    gt_boxes, gt_cls = load_gt(os.path.join(DATA, "test", "labels", name), w, h)
    for c in gt_cls:
        n_gt[c] += 1

    preds, _ = detector.detect(img)
    preds = sorted(preds, key=lambda d: -d["confidence"])[:300]

    for c in range(NC):
        p = [d for d in preds if d["label"] == detector.CLASS_NAMES[c]]
        if not p:
            continue
        pb = np.array([d["box"] for d in p], dtype=float)
        gb = gt_boxes[gt_cls == c]
        matched = np.zeros((len(p), len(IOUS)), dtype=bool)
        if len(gb):
            ious = iou_matrix(pb, gb)
            for t, thr in enumerate(IOUS):
                used = np.zeros(len(gb), dtype=bool)
                for i in range(len(p)):
                    cand = np.where(used, -1.0, ious[i])
                    j = int(cand.argmax())
                    if cand[j] >= thr:
                        used[j] = True
                        matched[i, t] = True
        for i, d in enumerate(p):
            scores[c].append(d["confidence"])
            hits[c].append(matched[i])
    if (k + 1) % 100 == 0:
        print(f"{k + 1}/{len(images)} images, {time.time() - start:.0f}s")

ap = np.zeros((NC, len(IOUS)))
for c in range(NC):
    if n_gt[c] == 0 or not scores[c]:
        continue
    order = np.argsort(-np.array(scores[c]))
    tp = np.array(hits[c])[order].astype(float)
    for t in range(len(IOUS)):
        ctp = np.cumsum(tp[:, t])
        cfp = np.cumsum(1 - tp[:, t])
        ap[c, t] = compute_ap(ctp / n_gt[c], ctp / (ctp + cfp))

print(f"{'class':14s} {'GT':>5s} {'AP50':>7s} {'AP50-95':>8s}")
for c in range(NC):
    print(f"{detector.CLASS_NAMES[c]:14s} {n_gt[c]:5d} {ap[c, 0] * 100:7.1f} {ap[c].mean() * 100:8.1f}")
print(f"ONNX pipeline  mAP@50: {ap[:, 0].mean() * 100:.2f}%   mAP@50-95: {ap.mean() * 100:.2f}%")
print("PyTorch (Ultralytics) reference: mAP@50 93.94%   mAP@50-95 52.62%")