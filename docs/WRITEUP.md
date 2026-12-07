# Detection QA for Cyvl

Cyvl turns street surveys into pavement condition scores and shows the cracks, patches and potholes behind them. If those detections feed a score, which ones should a reviewer check first? I built Detection QA to test a review queue on public road images and flag changes from a reference batch. [Cyvl pavement assessment](https://cyvl.com/solutions/pavement/)

## What I built

- A review ranking that uses detector confidence, disagreement between two input sizes, overlapping classes, and box size and position.
- A local review queue showing the frame and predicted boxes. Reviewers accept, reject or relabel, and decisions are saved in SQLite and can be exported to CSV.
- A batch report that compares detection counts, confidence, class mix, brightness and blur. A separate Boston 311 chart suggests where a new survey might start.

## How I tested it

I used 2,000 labeled RDD2022 images. Czech data gave 1,200 training images and three 200-image sets for validation, drift reference and a same-country control. India gave 200 images as the new-streets batch. I split sorted image IDs in blocks so neighboring frames mostly stay together. I trained YOLOv8n for 12 epochs on a local GPU and scored predictions against the labels with one-to-one, class-aware matching at IoU 0.50. The random baseline is what you'd get reviewing the same number of predictions in random order.

## Results

The model reached 0.127 mAP50. The first 70 of 464 Czech predictions in the queue contained 69 of the batch's 424 false positives (16.3%). A random sample of 70 would contain about 64 false positives on average (15.1%). With missed defects included in the total, the queue surfaced 13.8% of errors versus 12.8% at random. The Czech holdout triggered zero alerts. The Indian batch triggered alerts for confidence, detections per image, brightness and blur. [QA report](../results/qa.json), [drift data](../results/drift.json)

## What surprised me

More training raised mAP50 but the validation queue was still empty at a 0.25 confidence floor. At 0.025 the queue was usable, but it was full of false positives and had no correct pothole detections. The rules help a little on this split. I'd need a separate test on different routes to know if that holds up.

## What I'd test with field data

I'd freeze the rules and test on held-out routes and capture days labeled by pavement reviewers. I'd track review time, false positives corrected, and defects found in a separate audit of images or street segments. With real survey metadata I could compare drift by camera, weather and road type, then check whether alerts line up with more reviewer disagreement or errors. Right now this only covers 2D images and label overlap. It says nothing about lidar, 360-degree capture or ASTM pavement scores.
