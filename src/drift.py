"""Compare held-out batches with image-level tests and fixed effect thresholds."""
import json

import numpy as np
from scipy.stats import ks_2samp

from .data_prep import CLASSES, RESULTS
from .db import connect
from .detect import PRIMARY

ALPHA = 0.05 / 5
KS_MIN = 0.20
TV_MIN = 0.15
PERMUTATIONS = 1999


def ks(reference, candidate):
    if min(len(reference), len(candidate)) < 20:
        return {"effect": None, "p": None, "threshold": KS_MIN, "alert": None,
                "reference_n": len(reference), "candidate_n": len(candidate)}
    test = ks_2samp(reference, candidate, method="asymp")
    effect, p = float(test.statistic), float(test.pvalue)
    return {"effect": effect, "p": p, "threshold": KS_MIN,
            "reference_n": len(reference), "candidate_n": len(candidate),
            "alert": effect >= KS_MIN - 1e-12 and p <= ALPHA}


def share(counts):
    total = counts.sum()
    return counts / total if total else np.zeros(len(CLASSES))


def class_mix(reference, candidate):
    left, right = reference.sum(axis=0), candidate.sum(axis=0)
    result = {"effect": None, "p": None, "threshold": TV_MIN, "alert": None,
              "reference_share": share(left).tolist(), "candidate_share": share(right).tolist()}
    if min(left.sum(), right.sum()) < 20:
        return result

    def distance(a, b):
        return float(np.abs(share(a) - share(b)).sum() / 2)

    observed = distance(left, right)
    all_images = np.concatenate((reference, candidate))
    rng = np.random.default_rng(42)
    total = left + right
    extreme = 0
    for _ in range(PERMUTATIONS):
        selection = rng.permutation(len(all_images))[:len(reference)]
        counts = all_images[selection].sum(axis=0)
        extreme += distance(counts, total - counts) >= observed - 1e-12
    p = (extreme + 1) / (PERMUTATIONS + 1)
    return {**result, "effect": observed, "p": p, "alert": observed >= TV_MIN - 1e-12 and p <= ALPHA}


def batch(connection, split):
    images = connection.execute("SELECT * FROM images WHERE split=? ORDER BY id", (split,)).fetchall()
    if not images:
        raise ValueError(f"No images available for {split}")
    features = {"median confidence": [], "detections per image": [], "brightness": [], "blur": []}
    classes = np.zeros((len(images), len(CLASSES)), dtype=int)
    for index, image in enumerate(images):
        detections = connection.execute(
            "SELECT cls, confidence FROM detections WHERE image_id=? AND size=?",
            (image["id"], PRIMARY),
        ).fetchall()
        for detection in detections:
            classes[index, detection["cls"]] += 1
        if detections:
            features["median confidence"].append(float(np.median([d["confidence"] for d in detections])))
        features["detections per image"].append(len(detections))
        for name in ("brightness", "blur"):
            features[name].append(image[name])
    return features, classes


def run():
    comparisons = {}
    with connect() as connection:
        reference, reference_classes = batch(connection, "reference")
        for split, title in (("control", "Czech holdout"), ("new_streets", "India new streets")):
            features, classes = batch(connection, split)
            tests = {name: ks(values, features[name]) for name, values in reference.items()}
            tests["class mix"] = class_mix(reference_classes, classes)
            alerts = [test["alert"] for test in tests.values() if test["alert"] is not None]
            status = "Insufficient data"
            if alerts:
                status = "Drift detected" if any(alerts) else "No drift detected"
            comparisons[split] = {
                "title": title, "reference_images": len(reference_classes),
                "candidate_images": len(classes), "status": status,
                "assessed_signals": len(alerts), "tests": tests,
            }
    report = {"reference": "Czech reference", "per_test_alpha": ALPHA, "comparisons": comparisons}
    (RESULTS / "drift.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for comparison in comparisons.values():
        print(comparison["title"], comparison["status"])


if __name__ == "__main__":
    run()
