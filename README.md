# Automated PCB Defect Detection (YOLOv8)

Detects 8 PCB defect types (falsecopper, missinghole, mousebite, opencircuit,
pinhole, scratch, shortcircuit, spur) from an image.

## Results (YOLOv8m, held-out test set, 968 images)
mAP@50 93.94% | mAP@50-95 52.62% | precision 93.6% | recall 92.7%
CPU inference on a laptop: about 290.6 ms per image.

## Dataset
Roboflow Universe, 'Obj detection-pcb-defects-yolov8' by Bare PCB defects, v2, CC BY 4.0.

## Setup
python3 -m venv venv && source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

Download best.pt from the Releases page and put it in weights/best.pt.

## Run
python test_model.py

## Status
Model trained and verified locally. FastAPI prediction endpoint, dashboard,
cloud deployment and Raspberry Pi hardware are in progress.