"""Fine-tune YOLOv8n and save validation metrics from the best checkpoint."""
import argparse
import json
import os

from .data_prep import CLASSES, DATA, RESULTS

DEFAULT_EPOCHS = 12


def train(epochs, device):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(RESULTS / "ultralytics"))
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    RESULTS.mkdir(exist_ok=True)
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA / "dataset.yaml"), epochs=epochs, imgsz=416, batch=8,
        workers=0, seed=42, device=device, amp=False, plots=False,
        project=str(RESULTS / "runs"), name="yolov8n", verbose=False,
    )
    checkpoint = model.trainer.best
    metrics = YOLO(str(checkpoint)).val(
        data=str(DATA / "dataset.yaml"), imgsz=416, batch=8,
        workers=0, device=device, plots=False,
        project=str(RESULTS / "runs"), name="validation",
    )
    box = metrics.box
    summary = {
        "checkpoint": checkpoint.relative_to(RESULTS).as_posix(),
        "epochs": epochs, "validation_images": len(list((DATA / "images/val").glob("*.jpg"))),
        "mAP50": float(box.map50), "mAP50_95": float(box.map),
        "per_class": {
            CLASSES[int(cls)]: {"precision": float(box.p[i]), "recall": float(box.r[i])}
            for i, cls in enumerate(box.ap_class_index)
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    train(args.epochs, args.device)
