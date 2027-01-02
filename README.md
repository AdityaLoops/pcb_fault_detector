# PCB Defect Inspection

Automated Optical Inspection for printed circuit boards: upload a photo of a PCB and get back every detected defect with its type, position and confidence, plus an overall PASS or FAIL.

**Live demo: https://pcb-fault-detection-ten.vercel.app**

ECE minor project, NIT Jalandhar. By Aditya Raj Verma and Kajal. Supervisor: Dr. Balwinder Raj.

![Landing page](docs/landing.png)

| FAIL result | PASS result |
|---|---|
| ![FAIL](docs/result-fail.png) | ![PASS](docs/result-pass.png) |

## What it does

- Detects 8 defect types: `falsecopper`, `missinghole`, `mousebite`, `opencircuit`, `pinhole`, `scratch`, `shortcircuit`, `spur`.
- Returns bounding boxes, confidence scores, per-class counts and a PASS/FAIL status.
- Runs without PyTorch in production: the model is exported to ONNX and served with ONNX Runtime from a FastAPI app on Vercel.

## How it works

```
Browser (dashboard) --photo--> FastAPI /predict --> letterbox to 640x640
                                                     |
                                              ONNX Runtime (YOLOv8m)
                                                     |
browser <-- JSON + annotated image <-- NMS + box decoding (NumPy/OpenCV)
```

- **Model:** YOLOv8m, fine-tuned from COCO weights (transfer learning).
- **Backend:** FastAPI with Pydantic-validated responses. Uploads are checked for type, size and validity.
- **Frontend:** plain HTML, CSS and JavaScript. Large photos are shrunk in the browser before upload.
- **Inference code:** `detector.py` implements preprocessing (letterbox), decoding and class-aware NMS without `ultralytics`.

### API

`GET /health` returns the service status and class names.

`POST /predict` takes a multipart upload in the `file` field and returns:

```json
{
  "status": "FAIL",
  "total_defects": 2,
  "defect_breakdown": {"missinghole": 1, "opencircuit": 1},
  "detections": [
    {"label": "missinghole", "confidence": 0.675, "box": [325, 133, 345, 142]},
    {"label": "opencircuit", "confidence": 0.512, "box": [397, 382, 408, 389]}
  ],
  "inference_ms": 156.7,
  "annotated_image": "data:image/jpeg;base64,..."
}
```

Boxes are `[x1, y1, x2, y2]` in pixels of the image that was sent. Interactive docs are at `/docs`.

## Results

Dataset: Roboflow Universe, *Obj detection-pcb-defects-yolov8* by Bare PCB defects, version 2 (CC BY 4.0). 9,666 images at 640 x 640: 7,731 train, 967 validation and 968 test. See the [dataset page](https://universe.roboflow.com/bare-pcb-defects/obj-detection-pcb-defects-yolov8).

### Deployed-pipeline check

`eval_onnx.py` runs `detector.py`, the ONNX pipeline used in production, over all 968 test images and computes mAP with our own evaluator: **94.94% mAP@50** and **53.96% mAP@50-95**. Ultralytics' PyTorch evaluation of the same weights gives 93.94% and 52.62%. The roughly one-point gap is probably down to differences between the two scoring implementations, not the model. It shows the ONNX export and our own decoding code do not lose accuracy. Treat the Ultralytics figures as the model's official test score.

### Final model (YOLOv8m), held-out test set

| Metric | Value |
|---|---|
| mAP@50 | **93.94%** |
| mAP@50-95 | 52.62% |
| Precision | 93.6% |
| Recall | 92.7% |

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| falsecopper | 0.986 | 0.972 | 0.983 | 0.566 |
| missinghole | 0.831 | 0.888 | 0.883 | 0.425 |
| mousebite | 0.969 | 0.940 | 0.966 | 0.550 |
| opencircuit | 0.933 | 0.892 | 0.932 | 0.468 |
| pinhole | 0.915 | 0.921 | 0.917 | 0.382 |
| scratch | 0.968 | 0.973 | 0.975 | 0.835 |
| shortcircuit | 0.917 | 0.910 | 0.922 | 0.480 |
| spur | 0.966 | 0.920 | 0.938 | 0.504 |

`missinghole` is the weakest class. `pinhole` has the lowest mAP@50-95, so its boxes are less tight.

### Baseline vs improved (validation set)

| | YOLOv8s | YOLOv8m |
|---|---|---|
| mAP@50 | 92.2% | 94.1% |
| mAP@50-95 | 48.7% | 52.1% |
| Precision | 91.7% | 93.7% |
| Recall | 88.1% | 91.8% |
| Parameters | 11.1 M | 25.9 M |

The YOLOv8s baseline weights were lost when a Colab session ended, so only YOLOv8m is available to download. A second YOLOv8s run with the same settings reproduced the numbers (92.05% mAP@50).

### Latency

Time for the model call only, one image, 640 x 640 input. These are small samples on single machines, so treat them as rough.

| Setup | Time per image |
|---|---|
| Tesla T4 GPU, PyTorch | 10.4 ms |
| Laptop CPU (Intel i5-13500H), PyTorch | 290.6 ms |
| Laptop CPU (Intel i5-13500H), ONNX Runtime | 156.7 ms |
| Vercel free serverless function, ONNX Runtime | about 1 s |

### Compared with published work

| Work | Approach | Reported result |
|---|---|---|
| TDD-Net (Ding et al., CAAI Trans. Intell. Technol., 2019, [DOI](https://doi.org/10.1049/trit.2019.0019)) | Faster R-CNN based | mAP 98.90% on the 6-class PKU dataset |
| YOLOv8-TDD (J. Electronic Testing, 2024, [DOI](https://doi.org/10.1007/s10836-024-06146-2)) | Modified YOLOv8 | mAP@0.5 95.71% |
| This project | Standard YOLOv8m, 8-class dataset | mAP@50 93.94% |

This is not a like-for-like comparison: the datasets differ and YOLOv8-TDD modifies the architecture. It is listed for context only.

## Run it locally

Use Python 3.12 (ONNX Runtime had no wheels for Python 3.15 when this was built).

```bash
git clone https://github.com/AdityaLoops/pcb_fault_detector.git
cd pcb_fault_detector
python3.12 -m venv venv-slim
source venv-slim/bin/activate
pip install -r requirements.txt
```

Download `best.onnx` from the [v1.1 release](https://github.com/AdityaLoops/pcb_fault_detector/releases/tag/v1.1) into `weights/`, then:

```bash
uvicorn main:app --reload
```

Open http://127.0.0.1:8000.

### PyTorch scripts (optional)

`test_model.py`, `torch_check.py` and `main_torch.py` use the original PyTorch model. Download `best.pt` from the [v1.0 release](https://github.com/AdityaLoops/pcb_fault_detector/releases/tag/v1.0) into `weights/`, then install `requirements-torch.txt` in a separate virtual environment. Run the older API with `uvicorn main_torch:app --reload`.

### Export to ONNX

`export_onnx.py` converts `best.pt` to `best.onnx` at 640 x 640 using Ultralytics. It was run in Google Colab for this project. `infer_onnx.py <image>` runs the ONNX model from the command line and prints detections and timing, which is how the output was checked against PyTorch: same labels and confidences, boxes within one pixel.

### Deploy to Vercel

`deploy.sh` copies the needed files into `../pcb-vercel` and runs `npx vercel --prod`. It needs `weights/best.onnx` and a Vercel login.

## Training

Google Colab, Tesla T4, Ultralytics. Both models use 640 px images, batch 16 and automatic optimiser selection (AdamW). YOLOv8s ran for 50 epochs (about 2.1 hours). YOLOv8m ran for 60 epochs (about 4 hours); the run was interrupted near epoch 55 and resumed from a checkpoint to finish.

## Limitations

- Only the 8 trained defect types are detected. Other faults are not.
- PASS means nothing was detected above the 0.30 confidence threshold. It does not prove a board is perfect.
- All accuracy numbers come from images of the same dataset. Performance on other cameras, lighting and boards has not been measured.
- Defects are tiny (often about 16 x 10 pixels), so very large photos that get shrunk to 640 px can lose detail.
- One training run per model, so run-to-run variation is unknown.

## Roadmap

- Test on real phone photographs of boards
- Hardware stage: Raspberry Pi with a camera, and an ESP32 driving pass/fail indicators
- Compare against the 6-class PKU dataset for a direct comparison with the literature
- Try quantisation and smaller models to cut latency

## Project layout

```
detector.py              ONNX inference: preprocessing, decoding, NMS, drawing
main.py                  FastAPI app (uses detector.py)
main_torch.py            earlier FastAPI app using PyTorch
export_onnx.py           .pt to .onnx conversion
infer_onnx.py            command-line ONNX check with timing
inspect_onnx.py          prints the ONNX input and output shapes
test_model.py            command-line PyTorch check
torch_check.py           PyTorch detections for comparison
frontend/                dashboard (HTML, CSS, JS)
deploy/, deploy.sh       Vercel deployment files
docs/                    screenshots
requirements.txt         runtime dependencies (ONNX)
requirements-torch.txt   PyTorch scripts dependencies
```

## Credits and licence

- Code: MIT, see [LICENSE](LICENSE).
- Dataset: *Obj detection-pcb-defects-yolov8* by Bare PCB defects on Roboflow Universe, CC BY 4.0. Changes: none to the images; we used version 2 as published.
- Model: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), pretrained on COCO.
- Dashboard images: [add the source and licence of the background photo and the board image here].
