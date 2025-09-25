import os
import time
import argparse
import numpy as np
import cv2
import imutils

# TF/Keras
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Optional CSV output
try:
    import pandas as pd
except Exception:
    pd = None  # handled later

from imutils.video import VideoStream


def setup_gpu_memory_growth():
    """Enable memory growth for all visible GPUs (if any)."""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if not gpus:
        return
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print("[WARN] Could not set memory growth:", e)


def load_face_detector(face_dir: str):
    """
    Load OpenCV DNN face detector (Res10 SSD).
    Expects:
      - deploy.prototxt
      - res10_300x300_ssd_iter_140000.caffemodel
    """
    proto = os.path.join(face_dir, "deploy.prototxt")
    weights = os.path.join(face_dir, "res10_300x300_ssd_iter_140000.caffemodel")

    if not os.path.exists(proto) or not os.path.exists(weights):
        raise FileNotFoundError(
            "Face detector files not found. Expected:\n"
            f"  {proto}\n  {weights}\n"
            "Download from OpenCV model zoo and place them under the face_dir."
        )
    net = cv2.dnn.readNetFromCaffe(proto, weights)
    return net


def detect_and_predict_mask(frame, face_net, mask_model, conf_thresh=0.5):
    """
    Detect faces in the frame and run mask/no-mask prediction.
    Returns:
      - boxes: list of (startX, startY, endX, endY)
      - preds: list of (mask_prob, no_mask_prob)
    """
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                 (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    faces = []
    boxes = []

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < conf_thresh:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        # clamp to image bounds
        startX, startY = max(0, startX), max(0, startY)
        endX, endY = min(w - 1, endX), min(h - 1, endY)

        face = frame[startY:endY, startX:endX]
        if face.size == 0:
            continue

        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = img_to_array(face)
        face = preprocess_input(face)
        faces.append(face)
        boxes.append((startX, startY, endX, endY))

    preds = []
    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = mask_model.predict(faces, batch_size=32, verbose=0)
    return boxes, preds


def compute_unmasked_ratio(preds):
    """
    Given a list of (mask_prob, no_mask_prob), compute % of unmasked.
    Ensures a minimum of 10% as in your original logic (optional).
    """
    if len(preds) == 0:
        return 0.0

    masked = 0
    unmasked = 0
    for p in preds:
        mask_prob, no_mask_prob = float(p[0]), float(p[1])
        if mask_prob > no_mask_prob:
            masked += 1
        else:
            unmasked += 1

    ratio = (unmasked / max(1, (masked + unmasked))) * 100.0

    # keep or remove this “lower bound 10%” depending on your intention
    if ratio < 10:
        ratio = 10.0
    return ratio


def maybe_write_csv(csv_path, unmasked_ratio):
    """
    Writes a single-row CSV with column 'maskless_ratio'.
    If pandas is unavailable, prints a warning and skips.
    """
    if not csv_path:
        return

    if pd is None:
        print("[WARN] pandas is not installed; skipping CSV write.")
        return

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df = pd.DataFrame([{"maskless_ratio": unmasked_ratio}])
    df.to_csv(csv_path, index=False)
    print(f"[INFO] CSV written to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Real-time Face Mask Detector")
    parser.add_argument("--face", "-f", type=str, required=True,
                        help="Path to face detector directory "
                             "(contains deploy.prototxt & res10_*.caffemodel)")
    parser.add_argument("--model", "-m", type=str, required=True,
                        help="Path to trained Keras mask classifier model")
    parser.add_argument("--conf", "-c", type=float, default=0.5,
                        help="Minimum face detection confidence")
    parser.add_argument("--csv", type=str, default=None,
                        help="Optional path to output CSV (e.g., data/dataset.csv)")
    parser.add_argument("--width", type=int, default=800,
                        help="Resize width for display")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index for VideoStream")
    args = parser.parse_args()

    setup_gpu_memory_growth()

    print("[INFO] Loading face detector...")
    face_net = load_face_detector(args.face)

    print("[INFO] Loading mask classifier...")
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Mask model not found at: {args.model}")
    mask_model = load_model(args.model)

    print("[INFO] Starting video stream...")
    vs = VideoStream(src=args.camera).start()
    time.sleep(2.0)

    last_unmasked_ratio = 0.0

    try:
        while True:
            frame = vs.read()
            if frame is None:
                print("[WARN] Empty frame from camera.")
                break

            frame = imutils.resize(frame, width=args.width)
            boxes, preds = detect_and_predict_mask(frame, face_net, mask_model, args.conf)

            # draw results
            for (box, pred) in zip(boxes, preds):
                (startX, startY, endX, endY) = box
                (mask_prob, no_mask_prob) = pred
                label = "mask" if mask_prob > no_mask_prob else "no-mask"
                color = (0, 255, 0) if label == "mask" else (0, 0, 255)
                pct = max(mask_prob, no_mask_prob) * 100.0
                text = f"{label}: {pct:.2f}%"

                y = startY - 10 if startY - 10 > 10 else startY + 10
                cv2.putText(frame, text, (startX, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
                cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

            # compute & show ratio text
            last_unmasked_ratio = compute_unmasked_ratio(preds)
            cv2.putText(frame, f"Unmasked ratio: {last_unmasked_ratio:.2f}%",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("Mask Detector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        cv2.destroyAllWindows()
        vs.stop()

        if args.csv:
            maybe_write_csv(args.csv, last_unmasked_ratio)


if __name__ == "__main__":
    main()
