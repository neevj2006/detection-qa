"""Download two country archives and prepare deterministic grouped YOLO splits."""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "prepared"
RESULTS = ROOT / "results"
CLASSES = ("D00", "D10", "D20", "D40")
ARCHIVE = "https://ndownloader.figshare.com/files/38030910"


def download(country):
    from remotezip import RemoteZip

    path = ROOT / "data" / "cache" / f"{country}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        partial = path.with_suffix(".part")
        with RemoteZip(ARCHIVE, timeout=120) as outer:
            with outer.open(f"RDD2022/{country}.zip") as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
        partial.replace(path)
    return path


def prepare():
    counts = {}
    for country, sizes in (
        ("Czech", {"train": 1200, "val": 200, "reference": 200, "control": 200}),
        ("India", {"new_streets": 200}),
    ):
        with ZipFile(download(country)) as archive:
            images = {Path(p).stem: p for p in archive.namelist() if "/train/images/" in p and p.lower().endswith(".jpg")}
            labels = {Path(p).stem: p for p in archive.namelist() if "/train/annotations/" in p and p.endswith(".xml")}
            keys = sorted(images.keys() & labels.keys())
            if len(keys) < sum(sizes.values()):
                raise ValueError(f"{country}: only {len(keys)} annotated images")
            # Shuffle contiguous blocks of 20 IDs to reduce leakage between nearby images.
            groups = [keys[i:i+20] for i in range(0, len(keys), 20)]
            groups = [group for group in groups if len(group) == 20]
            random.Random(42).shuffle(groups)
            keys = [key for group in groups for key in group]
            offset = 0
            for split, size in sizes.items():
                counts[split] = {"images": size, **dict.fromkeys(CLASSES, 0)}
                image_dir, label_dir = (DATA / folder / split for folder in ("images", "labels"))
                image_dir.mkdir(parents=True, exist_ok=True)
                label_dir.mkdir(parents=True, exist_ok=True)
                classes = Counter()
                for key in keys[offset:offset + size]:
                    (image_dir / f"{key}.jpg").write_bytes(archive.read(images[key]))
                    xml = ElementTree.fromstring(archive.read(labels[key]))
                    width, height = (float(xml.findtext(f"size/{dim}")) for dim in ("width", "height"))
                    rows = []
                    for obj in xml.findall("object"):
                        name = obj.findtext("name")
                        if name not in CLASSES:
                            continue
                        x1, y1, x2, y2 = [float(obj.findtext(f"bndbox/{dim}")) for dim in ("xmin", "ymin", "xmax", "ymax")]
                        x1, x2 = max(0, x1), min(width, x2)
                        y1, y2 = max(0, y1), min(height, y2)
                        if x2 > x1 and y2 > y1:
                            rows.append(f"{CLASSES.index(name)} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
                            classes[name] += 1
                    (label_dir / f"{key}.txt").write_text("\n".join(rows) + "\n")
                counts[split].update(classes)
                offset += size
    (DATA / "dataset.yaml").write_text(
        f"path: {json.dumps(DATA.as_posix())}\ntrain: images/train\nval: images/val\nnames: {list(CLASSES)}\n"
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "dataset.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    if parser.parse_args().download_only:
        for name in ("Czech", "India"):
            print(download(name))
    else:
        prepare()
