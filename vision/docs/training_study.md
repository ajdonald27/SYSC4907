# Drone detector training study

Run from 2026-11-28 to 2026-11-30. This document stands on its own.

## Questions and short answers

| Question | Answer |
|----------|--------|
| YOLO11 or YOLO26? | YOLO26. It scored higher in all 9 matched pairs, by 0.8 to 3.3 points. |
| Does a larger input image help? | Yes, more than anything else tested. Going from 640 to 960 added 5.6 to 8.4 points, and 960 to 1280 added 1.5 to 2.4. |
| Which model size? | Small (s) beat nano (n) at every input size. Medium (m) added little over small for YOLO26, and nothing for YOLO11 at 960 and 1280. |
| How many epochs? | 100. Doubling to 200 added only 0.4 to 1.2 points and doubled the training time. |
| What did we try on the Jetson? | YOLO26n at 1280 and YOLO26s at 960. Both held 30 fps for 30 minutes. YOLO26n at 1280 is the choice for now. See [Recommendation](#recommendation). |

Points are mAP50-95 shown as a percentage, so 58.9 to 62.1 is 3.2 points.

## What was tested

The system under test is the object detector alone, trained to find one class,
`UAV`.

| Item | Value |
|------|-------|
| Dataset | [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV), detection part |
| Images | 5200 train, 2600 validation, 2200 test |
| Models | YOLO11 and YOLO26 in sizes n, s and m, starting from COCO weights |
| Input sizes (`imgsz`) | 640, 960, 1280 |
| Training settings | AdamW, `lr0=0.002`, `warmup_bias_lr=0.0`, batch 8 (4 for m models at 1280), seed 42, default augmentation |
| Computer | RTX 4080 SUPER (16 GB), Ubuntu 24.04 |
| Software | Ultralytics 8.4.216, PyTorch 2.14.1 (CUDA 13.0) |

All scores below are on the **validation** images, using each run's `best.pt`.
This study did not use the test images.

The drones are small. On the training and validation images, more than half of
the boxes are under 16 pixels on their long side once the frame is scaled to 640.

### Stages

| Stage | What it does | Runs | State |
|-------|--------------|------|-------|
| A | Repeat YOLO11n and YOLO26n at 50 epochs with three seeds | 6 | not run |
| B | 100 against 200 epochs for 11n, 26n and 26m at 640 | 6 | complete |
| C | Both families, three sizes, three input sizes, 100 epochs | 18 (3 shared with B) | complete |
| D | Two more seeds for the leading candidates | 6 | complete |

### Terms used below

- **Epoch.** One pass over all the training images.
- **Input size (`imgsz`).** The frame is shrunk so its long side is this many
  pixels before the model sees it. Larger keeps more detail and takes longer.
- **Seed.** The number that fixes the random choices in training. Repeating a run
  with another seed shows how much of a score is chance.
- **mAP50-95.** A single accuracy score that combines precision and recall and
  rewards tight boxes. Higher is better.
- **Recall.** Of the drones really present, the share the model finds.
- **Small-drone recall.** Recall for drones under 16 pixels (frame scaled to
  640), with the confidence threshold set so there are 0.05 false alarms per
  image.
- **False alarms.** False detections per image, with the threshold set so that
  80 % of drones are found. Lower is better.

## Result 1: number of epochs

Stage B, input size 640. The 50-epoch column is from the earlier runs on branch
`yolo-training`, with the same training settings.

| Model | mAP at 50 | at 100 | at 200 | Training hours, 100 / 200 |
|-------|-----------|--------|--------|---------------------------|
| YOLO11n | 53.7 | 55.6 | 56.8 | 0.61 / 1.24 |
| YOLO26n | 57.0 | 58.9 | 59.9 | 0.81 / 1.63 |
| YOLO26m | not run | 62.1 | 62.6 | 1.36 / 2.73 |

Gains shrink quickly, so 100 epochs was used for every later run. The best epoch
of a run usually fell late (epoch 76 to 99 of 100). That alone does not mean the
model needs more epochs, since the learning rate falls towards the end of
whatever length is chosen.

## Result 2: model, size and input size

Stage C, 100 epochs, one seed each.

### mAP50-95

| Model | 640 | 960 | 1280 |
|-------|-----|-----|------|
| YOLO11n | 55.6 | 63.8 | 66.2 |
| YOLO26n | 58.9 | 65.5 | 67.0 |
| YOLO11s | 58.0 | 66.4 | 68.1 |
| YOLO26s | 60.7 | 67.2 | 69.0 |
| YOLO11m | 58.9 | 65.8 | 68.0 |
| YOLO26m | 62.1 | 67.7 | 69.3 |

### Small-drone recall (%)

| Model | 640 | 960 | 1280 |
|-------|-----|-----|------|
| YOLO11n | 77.9 | 88.8 | 91.3 |
| YOLO26n | 83.9 | 90.1 | 92.3 |
| YOLO11s | 84.1 | 90.2 | 93.2 |
| YOLO26s | 87.9 | 92.1 | 92.9 |
| YOLO11m | 84.9 | 90.5 | 93.8 |
| YOLO26m | 89.6 | 92.1 | 93.5 |

### False alarms per image

| Model | 640 | 960 | 1280 |
|-------|-----|-----|------|
| YOLO11n | 0.020 | 0.004 | 0.004 |
| YOLO26n | 0.010 | 0.005 | 0.004 |
| YOLO11s | 0.007 | 0.004 | 0.003 |
| YOLO26s | 0.008 | 0.003 | 0.004 |
| YOLO11m | 0.014 | 0.005 | 0.003 |
| YOLO26m | 0.006 | 0.003 | 0.002 |

How to read it: moving right (larger input) helps more than moving down (larger
model). YOLO26n at 960 (65.5) beats every model at 640. Differences in false
alarms at 960 and 1280 are as large as the differences between seeds, so they do
not separate the models.

YOLO26 has the higher mAP in every pair, but not always the better small-drone
recall or false-alarm rate: at 1280, YOLO11s and YOLO11m find slightly more
small drones than their YOLO26 versions.

## Result 3: how much is chance

Stage D, 100 epochs, seeds 42, 43 and 44.

| Model | Input | mAP per seed | Mean mAP | Mean small-drone recall |
|-------|-------|--------------|----------|-------------------------|
| YOLO26s | 960 | 67.2, 67.0, 67.2 | 67.1 | 92.2 % |
| YOLO26n | 1280 | 67.0, 67.1, 67.7 | 67.3 | 92.5 % |
| YOLO26s | 1280 | 69.0, 69.0, 68.8 | 68.9 | 93.2 % |

The same setup can differ by up to 0.7 points between seeds. Treat a gap under
about 1 point between two single runs as undecided. YOLO26s at 960 and YOLO26n
at 1280 are tied.

## Speed on the Jetson

The training and the scores above were done on the training server. The two
candidates were then tested on the Jetson on 2026-11-30 as TensorRT FP16
engines in 25W mode, with 30 fps requested, a threshold of 0.7 and a viewer
connected for 1805 of the 1830 seconds. Full results are in
[hardware_limits.md](../../yolo/docs/hardware_limits.md#result-3-trained-drone-detectors).

| Model | Input | Engine mAP | Server mAP (same weights) | Average frame rate | Mean processing per frame |
|-------|-------|------------|---------------------------|--------------------|---------------------------|
| YOLO26n | 1280 | 66.1 | 67.0 | 30.00 fps | 30.2 ms |
| YOLO26s | 960 | 66.5 | 67.2 | 29.98 fps | 31.9 ms |

In a 70-second trial at a threshold of 0.3, YOLO26s at 960 averaged only 29.4 fps
and dropped 43 of 2102 frames. The reason is not known.

### Estimates made before the Jetson runs

The detector-only figures below were
measured earlier with the COCO models
([hardware_limits.md](../../yolo/docs/hardware_limits.md): TensorRT FP16, 25W
mode). The full-pipeline column is an **estimate**: it adds the 5 ms per frame
that camera, drawing and encoding cost at input size 640.
The mAP column uses the mean over seeds where stage D has run.

**The estimates have not been confirmed.** The Jetson runs were limited to 30 fps,
so they do not show the highest rate either model can reach. Their mean
processing times (30.2 and 31.9 ms) correspond to about 33 and 31 fps, below the
estimates of 37 and 34 fps. The Jetson may run faster when more than 30 fps is
requested, as it did with the COCO YOLO26s, but this was not tested. Use the
measured figures above for planning.

| Model | Input | mAP | Detector only, measured | Full pipeline, estimated |
|-------|-------|-----|-------------------------|--------------------------|
| YOLO26n | 960 | 65.5 | 47.5 fps | about 38 fps |
| YOLO26n | 1280 | 67.3 | 45.6 fps | about 37 fps |
| YOLO26s | 960 | 67.1 | 40.8 fps | about 34 fps |
| YOLO26s | 1280 | 68.9 | 30.2 fps | about 26 fps |
| YOLO26m | 960 | 67.7 | 26.9 fps | below 30 fps |
| YOLO26m | 1280 | 69.3 | 16.3 fps | below 30 fps |

YOLO11 has not been timed on the Jetson.

## Recommendation

Use **YOLO26n at input size 1280** for now. The study chose it and **YOLO26s at
input size 960** to try on the Jetson, with **YOLO26n at 960** as the fallback.
The fallback was not needed, because both candidates held 30 fps.

- The first two are tied on accuracy and were the most accurate models expected
  to hold 30 fps.
- In the 30-minute runs YOLO26n at 1280 had about 3.1 ms to spare per frame and
  YOLO26s at 960 about 1.5 ms. Neither leaves much for radar and fusion work.
- YOLO26s at 1280 is 1.6 to 1.8 points better but is not expected to hold 30 fps.

This is not a final choice, because neither model has been tested on a real
drone with our camera. The weights are
listed in [yolo/models/README.md](../../yolo/models/README.md). The Jetson configs
use a threshold of 0.7 for now. It nearly removed detections in one still scene,
but it has not been tested on a real drone.

## What is still unknown

| Open question | Why it matters | What is needed |
|---------------|----------------|----------------|
| Accuracy with our camera, room and drone | DUT ranks the models but does not predict performance on our scene | Recorded and labelled footage, including scenes with no drone |
| False alarms on people and other non-drones indoors | At a threshold of 0.3, YOLO26s at 960 had a detection in 21.2 % of frames in a 70-second Jetson trial, and YOLO26n at 1280 in 3.3 %, assuming no drone was in view. At 0.7, the 30-minute runs had 1 frame and 0 frames with a detection, but in one still scene only. Every DUT validation image contains a drone, so the false-alarm figures here say little about empty rooms | Raw footage of drone-free scenes, used for testing and as training background images |
| Highest full-pipeline speed at 960 and 1280 | The 30-minute runs were limited to 30 fps | Runs on the Jetson with 60 fps requested |
| Speed with radar and fusion running | The candidates leave only 1.5 to 3.1 ms per frame | Repeat the 30-minute run with the full system |
| Speed in `MAXN_SUPER` power mode | It might bring YOLO26s at 1280 within reach | Repeat the speed runs |
| Cause of the engines' lower scores | Both candidates scored 0.7 to 0.9 points below the server, inside the 1-point limit | Validate the `.pt` files on the Jetson with square and rectangular padding |
| Performance on DUT test images | Validation was used to choose, so its scores are slightly optimistic | One test run of the final model |
| Seed variation for YOLO11 | The 11 against 26 comparison uses one seed per setup | Stage A, or repeats of YOLO11 candidates |

## How to repeat the training

All commands are run from `vision/study/`.

```bash
python3 -m venv .venv
.venv/bin/pip install ultralytics   # then check that torch sees the GPU
```

Unpack the DUT detection splits to `data/raw/{train,val,test}/{img,xml}`.
Convert them to YOLO labels with `convert_dataset.py` from branch
`yolo-training`, run from `data/` so that it writes `data/dataset/`. Copy
`data.yaml.example` to `data.yaml` and set the path.

```bash
.venv/bin/python dataset_stats.py                 # box sizes per split
.venv/bin/python study.py B                       # epochs
.venv/bin/python study.py C --epochs 100          # grid
.venv/bin/python study.py D yolo26s:960 yolo26n:1280 yolo26s:1280 --epochs 100
.venv/bin/python study.py report                  # table and summary.csv
```

Finished runs are skipped and interrupted runs resume. One stage uses the GPU at
a time. Training took 0.6 to 5 hours per run on this card.

## Where the raw results are

| Result | Location |
|--------|----------|
| One row per finished run | [summary.csv](../results/study/summary.csv) |
| Jetson runs of the two candidates | [hardware_limits.md](../../yolo/docs/hardware_limits.md#where-the-raw-results-are) |
| Settings, curves, logs and weights of each run | `runs/study/` on the training server only; not in Git and not backed up |
| Scripts | [study.py](../study/study.py), [train.sh](../study/train.sh), [dataset_stats.py](../study/dataset_stats.py) |
