"""Run two resolutions and persist all post-NMS predictions and image features."""
import argparse
import json
import os

from .data_prep import DATA, RESULTS
from .db import connect, initialize

PRIMARY, SECONDARY = 416, 512
CONFIDENCE_FLOOR = 0.025
SPLITS = ("val", "reference", "control", "new_streets")


def detect(device):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(RESULTS / "ultralytics"))
    import cv2
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    checkpoint = json.loads((RESULTS / "metrics.json").read_text())["checkpoint"]
    model = YOLO(str(RESULTS / checkpoint))
    initialize()
    with connect() as connection:
        # A rerun with reviews must use a separate database to preserve those decisions.
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("SELECT 1 FROM reviews LIMIT 1").fetchone():
            raise SystemExit("Archive results/detections.sqlite before rerunning inference with saved reviews.")
        connection.execute("DELETE FROM detections")
        connection.execute("DELETE FROM images")
        for split in SPLITS:
            paths = sorted((DATA / "images" / split).glob("*.jpg"))
            if not paths:
                raise ValueError(f"Empty split: {split}")
            ids = {}
            for size in (PRIMARY, SECONDARY):
                predictions = model.predict(
                    str(DATA / "images" / split), imgsz=size, device=device,
                    conf=CONFIDENCE_FLOOR, stream=True, batch=8, verbose=False, rect=False,
                )
                for prediction in predictions:
                    path = os.path.basename(prediction.path)
                    if size == PRIMARY:
                        height, width = prediction.orig_shape
                        gray = cv2.cvtColor(prediction.orig_img, cv2.COLOR_BGR2GRAY)
                        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
                        ids[path] = connection.execute(
                            "INSERT INTO images(path, split, width, height, brightness, blur) VALUES(?,?,?,?,?,?)",
                            (f"{split}/{path}", split, width, height, float(gray.mean()),
                             float(cv2.Laplacian(gray, cv2.CV_64F).var())),
                        ).lastrowid
                    connection.executemany(
                        """INSERT INTO detections(image_id,size,cls,confidence,x1,y1,x2,y2)
                           VALUES(?,?,?,?,?,?,?,?)""",
                        [(ids[path], size, int(cls), conf, x1, y1, x2, y2)
                         for x1,y1,x2,y2,conf,cls in prediction.boxes.data.cpu().tolist()],
                    )
            print(f"{split}: {len(ids)} images at {PRIMARY} and {SECONDARY}px", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    detect(parser.parse_args().device)
