"""Prioritize predictions and evaluate detection review separately from image review."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .data_prep import CLASSES, DATA, RESULTS
from .db import connect
from .detect import CONFIDENCE_FLOOR, PRIMARY, SECONDARY

BOX = ("x1", "y1", "x2", "y2")
REVIEW_BUDGET = 15
WEIGHTS = {"low confidence": 2, "resolution disagreement": 3, "class conflict": 2,
           "tiny box": 1, "edge-cut box": 1}
LOW_CONFIDENCE_UPPER = 0.10


def iou(a, b):
    width = max(0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    height = max(0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    overlap = width * height
    union = sum((box["x2"] - box["x1"]) * (box["y2"] - box["y1"]) for box in (a, b)) - overlap
    return overlap / union if union > 0 else 0.0


def match(predictions, targets, threshold=0.5):
    """Greedy, class-aware one-to-one matching in descending prediction confidence."""
    available = set(range(len(targets)))
    pairs = {}
    for p in sorted(range(len(predictions)), key=lambda i: (-predictions[i]["confidence"], i)):
        prediction = predictions[p]
        candidates = [t for t in sorted(available) if prediction["cls"] == targets[t]["cls"]]
        if candidates:
            target = max(candidates, key=lambda t: iou(prediction, targets[t]))
            if iou(prediction, targets[target]) >= threshold:
                pairs[p] = target
                available.remove(target)
    return pairs


def flags(box, peers, paired, width, height):
    area = (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])
    checks = {
        "low confidence": CONFIDENCE_FLOOR <= box["confidence"] < LOW_CONFIDENCE_UPPER,
        "resolution disagreement": not paired,
        "class conflict": any(p["cls"] != box["cls"] and iou(box, p) >= 0.5 for p in peers),
        "tiny box": area / (width * height) < 0.0025,
        "edge-cut box": min(box["x1"]/width, box["y1"]/height,
                            1-box["x2"]/width, 1-box["y2"]/height) <= 0.01,
    }
    return [reason for reason, active in checks.items() if active]


def labels(image):
    label = DATA / "labels" / Path(image["path"]).with_suffix(".txt")
    rows = []
    for line in label.read_text().splitlines():
        if line.strip():
            cls, x, y, w, h = map(float, line.split())
            width, height = image["width"], image["height"]
            rows.append(dict(zip(("cls", *BOX), (int(cls), (x-w/2)*width,
                             (y-h/2)*height, (x+w/2)*width, (y+h/2)*height))))
    return rows


def rate(number, total):
    return number / total if total else None


def budget_count(total, percent):
    return math.ceil(total * percent / 100)


def evaluate(rows, missed, images, truth_classes=None):
    ranked = sorted(rows, key=lambda r: (-r["score"], r["confidence"], r["id"]))
    fp = sum(r["fp"] for r in ranked)
    misses = sum(missed.values())
    flagged = [r for r in ranked if r["score"]]
    touched = {r["image_id"] for r in flagged}
    flagged_fp = sum(r["fp"] for r in flagged)
    curve = []
    for pct in range(101):
        count = budget_count(len(ranked), pct)
        subset = ranked[:count]
        subset_fp = sum(r["fp"] for r in subset)
        curve.append({
            "budget_percent": pct, "reviewed": count, "review_fraction": rate(count, len(rows)),
            "false_positives_caught": subset_fp, "precision": rate(subset_fp, count),
            "fp_recall": rate(subset_fp, fp), "all_error_recall": rate(subset_fp, fp + misses),
            "random_fp_recall": rate(count, len(rows)) if fp else None,
            "random_all_error_recall": rate(count * fp / len(rows), fp + misses) if rows else None,
        })
    report = {
        "images": images, "primary_detections": len(rows), "false_positives": fp,
        "confidence_floor": CONFIDENCE_FLOOR,
        "missed_ground_truth": misses, "flagged": len(flagged),
        "flag_precision": rate(flagged_fp, len(flagged)), "flag_fp_recall": rate(flagged_fp, fp),
        "flag_all_error_recall": rate(flagged_fp, fp + misses),
        "flagged_images": len(touched),
        "misses_on_flagged_images": sum(missed.get(i, 0) for i in touched),
        "per_rule": {
            reason: {"predictions": len(selected), "precision": rate(sum(r["fp"] for r in selected), len(selected)),
                     "fp_recall": rate(sum(r["fp"] for r in selected), fp)}
            for reason in WEIGHTS for selected in [[r for r in rows if reason in r["reasons"]]]
        },
        "curve": curve,
    }
    if truth_classes is not None:
        predicted = Counter(row["cls"] for row in rows)
        matched = Counter(row["cls"] for row in rows if not row["fp"])
        report["per_class_at_inference_floor"] = {
            name: {"predictions": predicted[cls], "annotations": truth_classes[cls],
                   "true_positives": matched[cls], "precision": rate(matched[cls], predicted[cls]),
                   "recall": rate(matched[cls], truth_classes[cls])}
            for cls, name in enumerate(CLASSES)
        }
    return report


def plot(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = report["curve"]
    x = [100 * (p["review_fraction"] or 0) for p in curve]
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for key, label, style in (
        ("fp_recall", "QA ranking · false positives", "-"),
        ("random_fp_recall", "Random · false positives", "--"),
        ("all_error_recall", "QA ranking · false positives + misses", "-"),
        ("random_all_error_recall", "Random · false positives + misses", "--"),
    ):
        ax.plot(x, [100 * p[key] if p[key] is not None else float("nan") for p in curve], style, label=label)
    budget = curve[REVIEW_BUDGET]
    if budget["review_fraction"] is not None:
        marker = 100 * budget["review_fraction"]
        ax.axvline(marker, color="0.65", linewidth=1)
        if budget["fp_recall"] is not None:
            ax.scatter(marker, 100 * budget["fp_recall"], color="C0", zorder=4)
    ax.set(xlabel="Primary detections reviewed (%)", ylabel="Errors surfaced (%)",
           title="Detection review on Czech validation images", xlim=(0, 100), ylim=(0, 102))
    ax.grid(alpha=0.15)
    ax.legend(loc="upper left")
    fig.savefig(RESULTS / "flagging_curve.png", dpi=160)
    plt.close(fig)


def run():
    reports = {}
    with connect() as connection:
        images = connection.execute("SELECT * FROM images ORDER BY id").fetchall()
        if not images:
            raise ValueError("Run detection before QA.")
        rows = defaultdict(list)
        misses = defaultdict(dict)
        truth_classes = defaultdict(Counter)
        counts = defaultdict(int)
        for image in images:
            image_id, split = image["id"], image["split"]
            detections = connection.execute(
                "SELECT * FROM detections WHERE image_id=? ORDER BY id", (image_id,)
            ).fetchall()
            primary = [d for d in detections if d["size"] == PRIMARY]
            secondary = [d for d in detections if d["size"] == SECONDARY]
            pairs = match(primary, secondary)
            flagged_rows = []
            for boxes, paired in ((primary, pairs.keys()), (secondary, pairs.values())):
                for index, box in enumerate(boxes):
                    reasons = flags(box, detections, index in paired, image["width"], image["height"])
                    score = sum(WEIGHTS[reason] for reason in reasons)
                    connection.execute("UPDATE detections SET score=?,reasons=? WHERE id=?",
                                       (score, json.dumps(reasons), box["id"]))
                    if box["size"] == PRIMARY:
                        flagged_rows.append({**dict(box), "reasons": reasons, "score": score})
            if split in ("val", "new_streets"):
                counts[split] += 1
                truth = labels(image)
                truth_classes[split].update(target["cls"] for target in truth)
                true_positives = match(primary, truth)
                misses[split][image_id] = len(truth) - len(true_positives)
                for index, box in enumerate(flagged_rows):
                    rows[split].append({**box, "fp": index not in true_positives})
        reports = {
            split: evaluate(rows[split], misses[split], count, truth_classes[split])
            for split, count in counts.items()
        }
    plot(reports["val"])
    (RESULTS / "qa.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
