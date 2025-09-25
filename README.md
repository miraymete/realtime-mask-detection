# Real-time Face Mask Detection (OpenCV + TensorFlow)

A compact, production-style implementation of real-time face mask detection using:
- OpenCV DNN (Res10 SSD) for fast face detection
- TensorFlow / Keras MobileNetV2-based classifier for mask vs no-mask
- Imutils for camera handling and resizing

This repository showcases practical computer vision engineering: clean modular code, configurable CLI, GPU-aware TensorFlow setup, and optional CSV logging for downstream analytics.

## Demo
- Live webcam feed with bounding boxes and labels (mask / no-mask)
- Confidence percentage per face
- On-screen unmasked ratio in real time
- Press `q` to quit

## Project Structure
- `masketanıma1.py` — main script with detection loop and CLI
- `models/face/` — OpenCV face detector files (Res10 SSD)
- `models/mask/` — Keras mask classifier (e.g., `mask_detector.h5`)

## Requirements
See `requirements.txt` for exact versions. Key packages:
- opencv-python
- tensorflow (or tensorflow-gpu)
- imutils
- numpy
- pandas (optional, for CSV export)

## Setup
```bash
# create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
. .venv/Scripts/Activate.ps1

# install dependencies
pip install -r requirements.txt
```

Download the models and place them as follows:
```
models/
  face/
    deploy.prototxt
    res10_300x300_ssd_iter_140000.caffemodel
  mask/
    mask_detector.h5
```

## Run
```bash
python masketanıma1.py \
  --face models/face \
  --model models/mask/mask_detector.h5 \
  --conf 0.5 \
  --width 800 \
  --camera 0
```
Optional CSV output:
```bash
python masketanıma1.py --face models/face --model models/mask/mask_detector.h5 --csv data/metrics.csv
```

## Why this project stands out
- Clean, modular, and documented Python code ready for production adaptation
- Uses a lightweight, widely-deployed OpenCV DNN face detector for speed
- MobileNetV2-based classifier for a strong latency/accuracy balance
- GPU-friendly TensorFlow configuration (auto memory growth)
- Configurable command-line interface for reproducibility
- Optional metrics logging for analytics pipelines

## Notes
- If the external monitor window does not show, ensure desktop access and camera permissions are enabled
- If camera index 0 fails, try 1 or 2
- You can remove the 10% lower bound for the unmasked ratio in `compute_unmasked_ratio`

## License
This project is licensed under the MIT License — see `LICENSE` for details.
