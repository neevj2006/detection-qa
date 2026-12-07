# Detection QA

A local review queue and drift monitor for road damage detections. I built it as a portfolio project for Cyvl.

Cyvl scores streets with ASTM D6433 and shows the cracks, patches and potholes behind each score. If detections feed a score, someone has to decide which ones to check first. This project tries one way to rank them, plus an alert for when a new batch of images looks different. It runs on public road images. See [Cyvl pavement assessment](https://cyvl.com/solutions/pavement/).

## Quick start

Use Python 3.11. If your default is newer and you use uv, replace the first command with `uv venv --seed --python 3.11 .venv`. The first run downloads about 750 MB of RDD2022 country archives and the YOLOv8n checkpoint. Training on CPU is slow.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe run.py data train detect qa drift test
.venv/Scripts/python.exe run.py boston
.venv/Scripts/python.exe run.py serve
```

The Boston step is optional. On Mac or Linux, use `.venv/bin/python`. With an NVIDIA GPU, install the CUDA builds of torch 2.9.1 and torchvision 0.24.1 and add `--device 0`. If the workspace is already prepared, run only the last command. Then open the [review queue](http://127.0.0.1:8000) or the [reports](http://127.0.0.1:8000/reports).

The Makefile has targets for `data`, `train`, `detect`, `qa`, `drift`, `serve`, `test` and `boston`. Run them in the order above, for example `make train DEVICE=0 EPOCHS=12`. If you have already reviewed a run, back up the SQLite database before regenerating predictions. CPU and GPU metrics can differ a little.

## Architecture

```mermaid
flowchart LR
    A[RDD2022 Czech and India] --> B[VOC to YOLO and grouped splits]
    B --> C[YOLOv8n fine-tuning]
    B --> D[416 px and 512 px predictions]
    C --> D
    D --> E[(SQLite)]
    E --> F[Review queue and CSV export]
    E --> G[Flag evaluation and drift reports]
    B --> G
    H[Boston 311 weekly counts] --> G
```

## Experiment

From RDD2022 I used 1,200 Czech training images, plus 200 each for Czech validation, drift reference and a same-country control. The new-streets batch is 200 labeled Indian images. With seed 42, I shuffled blocks of 20 sorted image IDs before splitting. The blocks keep nearby IDs together, which helps if IDs follow capture order. I didn't have route data to check for overlap between splits.

I trained YOLOv8n for 12 epochs and used the Czech validation set to pick the checkpoint and report mAP50. I measured review yield on both the Czech validation set and the Indian batch.

Both inference passes use the same weights and a 0.025 confidence floor. A five-epoch pilot gave few predictions at 0.25, and the 12-epoch model left its Czech validation queue empty at that cutoff. I lowered the floor after seeing the prediction counts, so both countries could be reviewed and all five drift signals had enough samples. This is an exploratory setting for a weak detector.

SQLite holds every post-NMS box from both passes and every evaluated image. The queue shows the top 15% of 416 px predictions that have flags. "All flagged" shows the full flagged set. Ties sort by lower confidence, then ID. The 512 px boxes are there for context and get flags too.

| Rule | Points | Why |
|---|---:|---|
| Confidence from 0.025 up to 0.10 | 2 | Low scores are worth a look |
| No same-class match at IoU 0.50 or more in the other pass | 3 | The detection may depend on input size |
| Different classes overlap at IoU 0.50 or more | 2 | Two damage labels compete for the same spot |
| Area under 0.25% of the image | 1 | Small features are hard to tell apart |
| Within 1% of an image edge | 1 | The damage may be cut off |

A 416 px prediction counts as a true positive if it matches an unused same-class annotation at IoU 0.50 or more, going in descending confidence order. Unmatched predictions are false positives, and unmatched annotations are misses. The 15% cutoff rounds up to a whole detection. The random baseline is the expected result of reviewing the same number of predictions at random. Misses count toward the all-errors denominator. The JSON also counts misses on flagged images, which is an upper bound if reviewers also hunt for damage the model missed. Review time would need a real user study.

Drift compares brightness and Laplacian variance on 256x256 grayscale frames, detections per image (zeros included), and median confidence per image that has at least one box. Each uses a two-sample KS test with a minimum distance of 0.20 and needs 20 or more images per batch. Class mix uses total variation (minimum 0.15) with an image-level permutation test and needs 20 or more predictions per batch. Each test needs p of 0.01 or less after a five-test Bonferroni correction. An alert fires when any signal meets both cutoffs. The report also says how many signals had enough samples. The p-values are approximate because road frames from the same trip are probably correlated.

## Results

The 12-epoch run on a local GPU reached 0.127 mAP50 and 0.043 mAP50-95 on Czech validation. At the review cutoff it missed 77 of 117 Czech annotations and 178 of 181 Indian annotations.

| Batch | Reviewed | False positives found | Random expectation | All errors found (random) |
|---|---:|---:|---:|---:|
| Czech validation | 70 of 464 (15.1%) | 69 of 424 (16.3%) | 64.0 of 424 (15.1%) | 13.8% (12.8%) |
| India new streets | 17 of 109 (15.6%) | 17 of 106 (16.0%) | 16.5 of 106 (15.6%) | 6.0% (5.8%) |

On Czech data the queue found about five more false positives than random review would on average. The full flagged set covered 439 of 464 predictions, with 92.3% flag precision and 95.5% false-positive recall. The 15% cutoff was needed to keep the queue short. At the 0.025 floor there were no correct alligator-crack or pothole detections.

| Czech class | Predictions / labels | Precision at 0.025 | Recall at 0.025 |
|---|---:|---:|---:|
| D00 longitudinal crack | 339 / 61 | 8.3% | 45.9% |
| D10 transverse crack | 110 / 32 | 10.9% | 37.5% |
| D20 alligator crack | 0 / 12 | undefined | 0.0% |
| D40 pothole | 15 / 12 | 0.0% | 0.0% |

The Czech holdout triggered none of the five drift signals. Median confidence, detections per image, brightness and blur triggered alerts on the Indian batch. Class mix stayed below the alert threshold.

[Model metrics](results/metrics.json) · [QA metrics](results/qa.json) · [Review curve](results/flagging_curve.png) · [Drift data](results/drift.json) · [Write-up](docs/WRITEUP.md)

## Limitations

- Small model, short training, one RDD2022 subset. The results only apply to these splits and thresholds.
- Cameras, road surfaces and labeling habits differ between countries. To tell whether accuracy dropped, I'd need to check predictions against labels in the new batch.
- A queue built from existing predictions can only surface false positives. Finding misses means reviewing images or adding proposals.
- The rules and weights are hand-tuned. Validation picked the checkpoint and I looked at it while building the queue, so results may be optimistic. Treat this as exploratory and freeze the ranking before testing on separate routes.
- Boston 311 counts reflect citizen reports and reporting habits. I don't have a verified Boston detector image set, so the weekly chart only hints at where to collect imagery.
- The project uses public 2D stills. Lidar, 360-degree surveys and pavement scores would need separate field validation.

## Data and licenses

- RDD2022 CRDDC 2022 release by Arya et al. The Figshare record lists CC BY 4.0. The pipeline converts the VOC annotations to YOLO and samples Czech and Indian images. Raw data and weights stay local. [Figshare](https://doi.org/10.6084/m9.figshare.21431547), [challenge data](https://crddc2022.sekilab.global/data/)
- City of Boston 2024 311 Service Requests, under PDDL. The project pulls weekly neighborhood totals for request types containing "pothole." [Boston open data](https://data.boston.gov/dataset/311-service-requests)
- Ultralytics YOLOv8n code and weights fall under Ultralytics licensing. [Ultralytics license](https://www.ultralytics.com/license)

## File guide

| File | What it does |
|---|---|
| `.gitignore` | Skips raw data, weights and local reviews. Keeps generated reports in Git. |
| `run.py` | Runs chosen stages in order. Gives Windows a way to run without Make. |
| `Makefile`, `requirements.txt` | Single commands and pinned packages. CPU by default. |
| `src/data_prep.py` | Downloads country ZIPs with HTTP ranges, builds YOLO splits, prints class counts. |
| `src/train.py` | Fine-tunes the nano detector and exports validation metrics from the best checkpoint. |
| `src/detect.py` | Runs 416 px and 512 px inference and stores predictions and image features. |
| `src/db.py` | SQLite schema, foreign keys, connection and transaction handling. |
| `src/qa_rules.py` | Scores and evaluates flags. Writes JSON and the review curve. |
| `src/drift.py` | Compares batches and writes alert status and thresholds. |
| `src/api.py` | Serves images, reviews and reports. Validates decisions and exports CSV. |
| `data/boston311.py` | Fetches weekly Boston totals and saves neighborhood counts locally. |
| `web/index.html`, `web/review.js` | Queue and overlay view. Sends review decisions. |
| `web/reports.html`, `web/reports.js` | QA, drift and Boston charts, read through the API. |
| `web/style.css` | Styles for both views, including narrow screens. |
| `tests/test_core.py`, `tests/test_api.py` | Tests for geometry, flags, drift and review math, plus smoke tests for queue, saving and export. |
| `results/` | Generated JSON and PNG files. Also holds ignored model runs and the database. |
| `docs/WRITEUP.md` | Short write-up for Cyvl with results from the local run. |
