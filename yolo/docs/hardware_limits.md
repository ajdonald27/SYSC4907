# Hardware limits and model choice on the Jetson

COCO models measured on 2026-11-24 (Results 1 and 2), trained drone detectors
on 2026-11-30 (Result 3). This document stands on its own; the step-by-step
record of the 2026-11-24 work is in [engineering_log.md](engineering_log.md).

## Questions and short answers

| Question | Answer |
|----------|--------|
| Can the Jetson run a larger model than YOLO26n? | Yes. YOLO26s and YOLO26m both held 30 frames per second (fps) through the whole pipeline. |
| Is 30 fps the limit? | No. The pipeline reached 41 to 48 fps depending on the model. The camera itself stops at 60 fps, and no model reached that. |
| Which COCO model is most accurate? | YOLO26m, on a standard public test set. It finds about twice as many cars as YOLO26n at the same settings. |
| Does a larger input image help? | For drones, yes on the DUT validation images ([training study](../../vision/docs/training_study.md)). Not shown for the COCO models or for our camera. It costs a lot of speed. |
| Can the trained drone detectors hold 30 fps? | Yes. `yolo26n_1280` and `yolo26s_960` both held 30 fps for 30 minutes with no slowdown from heat. `yolo26n_1280` has more time to spare. |
| Do the engines keep the drone detectors' accuracy? | Nearly. Both scored less than 1 point below the training server. |
| What do we recommend? | For drones, `yolo26n_1280` at 30 fps for now. Neither the model nor the threshold has been tested on a real drone with our camera. See [Recommendation](#recommendation). |

## What was tested

The system under test is the detection pipeline in this folder:

    camera -> object detector -> draw boxes -> H.264 video encoder -> network stream

| Item | Value |
|------|-------|
| Computer | NVIDIA Jetson Orin Nano Super developer kit, 8 GB memory |
| Camera | Raspberry Pi HQ camera (IMX477 sensor). It offers 1920x1080 at up to 60 fps, or 3840x2160 at up to 30 fps. |
| Detector | YOLO26 in three sizes: n (nano, smallest), s (small), m (medium) |
| Power mode | 25W. The board has a faster mode, `MAXN_SUPER`, that was not tested. |
| Video sent to the detector | 1280x720 |

### Terms used below

- **TensorRT engine.** A copy of the model compiled for this specific Jetson.
  It runs about three times faster than the original model file (`.pt`). All
  results below use engines, built with 16-bit numbers (FP16).
- **Input size (`imgsz`).** The detector does not see the full camera frame.
  The frame is shrunk to a square of this many pixels first. 640 is the
  standard. A larger value keeps more detail but takes longer.
- **Confidence threshold.** Each detection comes with a score from 0 to 1. Boxes
  below the threshold are discarded. Our stream currently uses 0.7.
- **Precision.** Of the boxes the detector reports, the share that are correct.
  Low precision means false alarms.
- **Recall.** Of the objects really present, the share the detector finds. Low
  recall means misses.
- **AP and mAP.** A single accuracy score from 0 to 1 that combines precision
  and recall over all thresholds. AP is for one class; mAP is the average over
  all classes. Higher is better.
- **COCO val2017.** A public set of 5000 labelled photos with 80 everyday
  object classes, including person and car. It is the standard benchmark for
  these models.

## Result 1: speed

### Full pipeline

Each run lasted 70 seconds with one viewer watching the stream. "Requested" is
the frame rate the pipeline was asked to hold.

| Model | Requested | Achieved | Peak power | Peak temperature |
|-------|-----------|----------|------------|------------------|
| YOLO26s | 30 fps | 29.9 fps | 9.3 W | 50 C |
| YOLO26m | 30 fps | 30.0 fps | 11.1 W | 53 C |
| YOLO26n | 60 fps | 48.3 fps | 9.6 W | 52 C |
| YOLO26s | 60 fps | 45.2 fps | 10.6 W | 53 C |
| YOLO26m | 60 fps | 41.1 fps | 15.3 W | 58 C |

Memory use peaked at 3.7 of 7.6 GB, so memory is not a limit.

Two cautions about these runs:

- The room was nearly dark and the scene (a desk) contained nothing the model
  detects. The cost of drawing many boxes was therefore not exercised.
  The sample frame is not in Git.
- 70 seconds is too short to show whether the board slows down once it is
  fully warm.

### Detector alone, by input size

This is the detector running as fast as it can on one stored 1280x720 frame,
with no camera or video encoder. It is an upper bound: at input size 640 the
full pipeline was 15 to 25 % slower than these figures.

| Model | Input 640 | Input 960 | Input 1280 |
|-------|-----------|-----------|------------|
| YOLO26n | 63.8 fps | 47.5 fps | 45.6 fps |
| YOLO26s | 58.4 fps | 40.8 fps | 30.2 fps |
| YOLO26m | 53.1 fps | 26.9 fps | 16.3 fps |

At input size 640 the three models are close in speed. At larger input sizes
they separate sharply: YOLO26m cannot reach 30 fps at 960 or 1280. The full
pipeline was not run at 960 or 1280 with the COCO models. Result 3 covers the
full pipeline for two drone detectors at these sizes.

## Result 2: accuracy

The scene in front of the camera does not change and contains no people or
vehicles, so accuracy could not be measured live. It was measured by running
each engine on the Jetson over COCO val2017.

### By model, input size 640

| Model | mAP (all 80 classes) | Person AP | Car AP |
|-------|----------------------|-----------|--------|
| YOLO26n | 0.403 | 0.518 | 0.370 |
| YOLO26s | 0.480 | 0.596 | 0.469 |
| YOLO26m | 0.527 | 0.631 | 0.521 |

These scores are close to the figures the model's authors publish, which
indicates the engines on the Jetson lose no accuracy.

### Effect of the confidence threshold

Each cell is precision / recall in percent, at input size 640.

| Class | Model | Threshold 0.3 | 0.4 | 0.5 | 0.7 (current) |
|-------|-------|---------------|-----|-----|---------------|
| Person | YOLO26n | 85 / 63 | 90 / 57 | 94 / 51 | 97 / 35 |
| Person | YOLO26s | 82 / 73 | 89 / 68 | 93 / 62 | 97 / 46 |
| Person | YOLO26m | 82 / 77 | 88 / 72 | 92 / 67 | 96 / 52 |
| Car | YOLO26n | 78 / 47 | 85 / 39 | 90 / 32 | 96 / 18 |
| Car | YOLO26s | 75 / 61 | 82 / 55 | 88 / 49 | 96 / 32 |
| Car | YOLO26m | 75 / 68 | 82 / 62 | 87 / 55 | 94 / 38 |

How to read it: with YOLO26m at the current threshold of 0.7, 96 % of reported
people are real, but only 52 % of the people in the photos are found. Lowering
the threshold to 0.4 finds 72 % of them, and 88 % of reports are still real.

These are figures for single photos. In live video the same person or car
appears in many frames, so the chance of detecting it at least once is higher.

### Effect of input size

| Model | Input | mAP | Person AP | Car AP |
|-------|-------|-----|-----------|--------|
| YOLO26n | 640 | 0.403 | 0.518 | 0.370 |
| YOLO26n | 960 | 0.391 | 0.535 | 0.423 |
| YOLO26n | 1280 | 0.331 | 0.480 | 0.434 |
| YOLO26s | 640 | 0.480 | 0.596 | 0.469 |
| YOLO26s | 960 | 0.452 | 0.592 | 0.506 |
| YOLO26s | 1280 | 0.383 | 0.533 | 0.499 |
| YOLO26m | 640 | 0.527 | 0.631 | 0.521 |
| YOLO26m | 960 | 0.465 | 0.588 | 0.541 |
| YOLO26m | 1280 | 0.387 | 0.498 | 0.524 |

Overall accuracy falls as the input grows. This is most likely a property of
the test set and not of the Jetson. COCO photos are about 640 pixels wide, so
an input of 960 or 1280 enlarges them, and objects become larger than the
models were trained to expect. Cars, which are often small in COCO photos, do
improve at 960.

This result must not be read as "a larger input is worse for our camera". Our
camera frames are 1280x720 or larger, so a larger input would keep real detail
instead of enlarging. Whether that helps with distant targets is still unknown.

## Result 3: trained drone detectors

Two detectors trained on DUT Anti-UAV (one class, `UAV`) were tested as
TensorRT FP16 engines in 25W mode. The weights are listed in
[models/README.md](../models/README.md). Each engine took about 14.5 minutes to
build.

### Accuracy on the DUT validation images

All 2600 images, batch 1, each engine at its own input size. Scores are
mAP50-95 as a percentage. The server column is the `.pt` score from training.

| Model | Input | Engine | Server | Difference |
|-------|-------|--------|--------|------------|
| `yolo26n_1280` | 1280 | 66.13 | 67.0 | -0.87 |
| `yolo26s_960` | 960 | 66.47 | 67.2 | -0.73 |

Both are inside the 1-point limit set for this test, so the `.pt` files were not
validated on the Jetson and the cause of the small drops is not known. One
known difference is that Ultralytics pads images to a square for engines,
while `.pt` validation uses rectangular padding by default. The 0.34-point gap
between the two engines is too small to choose between them: training the same
model with another seed changed its score by up to 0.7 points.

### Full pipeline for 30 minutes

Each run lasted 1830 seconds at 30 fps requested, with a confidence threshold
of 0.7. A viewer on the Jetson itself was connected for the first 1805 seconds,
so its decoding load is included. A second viewer recorded a 10-second clip
near the start. The board cooled for at least 3 minutes before each run.

| | `yolo26n_1280` | `yolo26s_960` |
|---|----------------|---------------|
| Average frame rate | 30.00 fps | 29.98 fps |
| Frame rate at the viewer | 30.00 fps | 29.98 fps |
| Lowest 5-second reading | 29.49 fps | 29.17 fps |
| Inference, mean / p95 / max | 28.7 / 29.8 / 49.7 ms | 30.4 / 31.3 / 59.3 ms |
| Processing per frame, mean (33.3 ms available) | 30.2 ms | 31.9 ms |
| Frames dropped before detection | 23 of 54915 (0.04 %) | 51 of 54914 (0.09 %) |
| Failed sends to the stream | 0 | 0 |
| Temperature, start / peak | 47.3 / 57.8 C | 47.7 / 57.8 C |
| Power, mean / peak | 11.0 / 11.5 W | 11.1 / 11.5 W |
| Peak memory, whole system | 3.36 of 7.6 GB | 3.38 of 7.6 GB |

- **Heat.** Every 5-minute average was between 29.97 and 30.00 fps. The
  temperature levelled off at about 57 C after 5 to 10 minutes, and inference
  did not slow down.
- **Time to spare.** `yolo26n_1280` has about 3.1 ms left per frame and
  `yolo26s_960` about 1.5 ms. Radar and fusion were not running.
- **`yolo26s_960` varies between runs.** In a 70-second trial at a threshold of
  0.3 it averaged 29.4 fps and dropped 43 of 2102 frames. The reason is not
  known, so its 30 fps result is less certain. `yolo26n_1280` averaged 29.87 fps
  in the same trial and dropped 10 of 2101 frames, 7 of them in the first
  5 seconds.
- **Memory.** Average use rose by about 100 MB between the first and last
  5 minutes of both runs, while swap stayed flat. This is for the whole system,
  so it does not show a leak, but it needs a longer run.
- **Fallback.** `yolo26n_960` was not tested, because both candidates held
  30 fps.

### Detections with no drone in view

The camera faced one still indoor scene: a wall, a door frame and a radiator.
This section assumes that no drone was in view, so it counts every detection as
a false alarm.

| Model | Threshold | Run | Frames with a detection |
|-------|-----------|-----|-------------------------|
| `yolo26n_1280` | 0.3 | 70 s trial | 68 of 2091 (3.3 %) |
| `yolo26n_1280` | 0.3 | stopped after 1546 s | 341 of 46362 (0.74 %) |
| `yolo26n_1280` | 0.7 | 1830 s | 0 of 54892 |
| `yolo26s_960` | 0.3 | 70 s trial | 437 of 2059 (21.2 %) |
| `yolo26s_960` | 0.7 | 1830 s | 1 of 54863 (0.002 %) |

The `yolo26n_1280` run at 0.3 was stopped early to change the threshold to 0.7.
It averaged 29.98 fps. There is no full 30-minute run at 0.3 for either model.

Two saved frames from the `yolo26s_960` trial show a false alarm. Both are on
the shiny top edge of the radiator, with scores of 0.40 and 0.51. The cause of
the other detections, including the one at 0.7, was not identified, because the
app does not log box positions or scores.

Two cautions about these counts:

- The runs at 0.3 and 0.7 were made at different times and have different
  lengths, and the rate changed between two runs of the same model. They are
  not a like-for-like comparison of thresholds or models.
- With no drone in view, they cannot show how many real drones a threshold of
  0.7 would miss. Small or distant drones may score lower.

## Recommendation

### Drone detection

Use **`yolo26n_1280` at input size 1280 and 30 fps** for now.

- It held 30 fps for 30 minutes and has about twice as much time to spare per
  frame as `yolo26s_960`.
- The two models are effectively tied on accuracy.
- The threshold of **0.7** is temporary. It nearly removed false alarms in one
  still scene, but it has not been tested on a real drone. Choose the model and
  threshold by running both models at several thresholds on the same labelled
  footage, with and without a drone at 5 to 15 m, including people walking.

### COCO models

This is the 2026-11-24 recommendation for general objects such as people and
cars. It does not apply to the drone detectors.

Use **YOLO26m at input size 640 and 30 fps**, and lower the confidence
threshold to about **0.4**.

- YOLO26m is the most accurate of the three and held 30 fps through the full
  pipeline with room to spare.
- Input size 640 is the only size at which YOLO26m can hold 30 fps.
- A threshold of 0.4 recovers many missed detections for a modest loss of
  precision. The radar check planned for this project is a second filter
  against false alarms.

The default threshold has not been changed in the code. It was raised to 0.7 on
2026-11-24 because weak boxes cluttered the video, and the right value depends
on how the team weighs a missed detection against a false alarm.

## What is still unknown

| Open question | Why it matters | What is needed |
|---------------|----------------|----------------|
| Accuracy on our own target, at real distances | COCO and DUT images rank the models but do not predict performance on our scene | Recorded and labelled footage from our camera, with a drone at 5 to 15 m |
| Drone confidence threshold | 0.7 may miss small or distant drones | The same footage, with both models run at several thresholds |
| False alarms in other scenes | Only one still scene was tested, with no people or movement | Footage with no drone, including people walking, in several rooms |
| Whether a larger input helps with distant targets on our camera | It helped on the DUT images, but not yet shown on our camera | The same footage |
| Speed with radar and fusion running | The drone detectors leave only 1.5 to 3.1 ms per frame | Repeat the 30-minute run with the full system |
| Memory growth | System memory rose by about 100 MB in each 30-minute run | A run of several hours that logs the memory of the app's process |
| Low-light behaviour | The project targets night-time use, and the camera image was mostly noise in a dim room | Tests of exposure, gain and added lighting |
| Behaviour over a long run with the COCO models | 70-second runs do not show slowdown from heat. The drone detectors have been run for 30 minutes (Result 3) | A run of 30 to 60 minutes |
| Speed in `MAXN_SUPER` power mode | The board may be faster than measured here | `sudo nvpmodel -m 2`, then repeat the speed runs |
| Delay from camera to screen | A proposed requirement with no measurement yet | Test T9 in [test_procedure.md](test_procedure.md) |
| What frame rate the system needs | Spare speed can be spent on accuracy only if the requirement is known | A decision by the team |

## How to repeat the measurements

All commands are run from `yolo/`. Dataset setup is in the
[README](../README.md#offline-evaluation).

```bash
# build an engine (11 to 19 minutes each); the output is yolo26m.engine
.venv/bin/yolo export model=yolo26m.pt format=engine quantize=16 imgsz=640 device=0

# full pipeline for 70 seconds at 30 fps, then at 60 fps
scripts/test_sustained.sh 70 --config config/trt_30fps.yaml --weights yolo26m.engine
scripts/test_sustained.sh 70 --config config/trt_60fps.yaml --weights yolo26m.engine

# detector alone on one frame
.venv/bin/python scripts/bench_models.py FRAME.jpg yolo26n.engine yolo26s.engine yolo26m.engine

# accuracy on COCO, with the person and car breakdown
.venv/bin/python scripts/eval_coco.py yolo26n.engine yolo26s.engine yolo26m.engine --classes person car
```

For the drone detectors, the weights and the DUT validation set must be copied
to `models/` and `datasets/dut/` first. The validation runs used a short script
that called Ultralytics with the same settings as the `yolo val` commands here.
Let the board cool for 3 minutes before each pipeline run.

```bash
# build the engines (about 15 minutes each)
.venv/bin/yolo export model=models/yolo26n_1280.pt format=engine quantize=16 imgsz=1280 device=0
.venv/bin/yolo export model=models/yolo26s_960.pt format=engine quantize=16 imgsz=960 device=0

# accuracy on the DUT validation images
.venv/bin/yolo val model=models/yolo26n_1280.engine data=datasets/dut/data.yaml imgsz=1280 batch=1 device=0
.venv/bin/yolo val model=models/yolo26s_960.engine data=datasets/dut/data.yaml imgsz=960 batch=1 device=0

# full pipeline: 1830 s gives 1805 s with a viewer
scripts/test_sustained.sh 1830 --config config/drone_26n_1280_30fps.yaml --label drone-26n-1280-conf07-30min
scripts/test_sustained.sh 1830 --config config/drone_26s_960_30fps.yaml --label drone-26s-960-conf07-30min
```

The configs use a threshold of 0.7. Set `model.conf` to 0.3 to repeat the
earlier trials.

An engine built for one input size only works at that size. The COCO 960 and 1280
engines were built with `imgsz=960` and `imgsz=1280` and renamed, for example
`yolo26m_960.engine`.

## Where the raw results are

All paths are under `experiments/`.

| Result | Location |
|--------|----------|
| Full pipeline runs | the five `20261124-09*_limits-*_detect` and `20261124-10*_limits-*_detect` folders |
| Detector alone | `20261124-limits_bench/bench_25W.json`, `20261124-coco-eval/bench_960_25W.json`, `bench_1280_25W.json` |
| COCO accuracy | `20261124-coco-eval/coco_val_640_25W_person_car.json`, and the `960` and `1280` files beside it |
| Drone engines, DUT accuracy | `20261130-dut-eval/yolo26n_1280_engine.json` and `yolo26s_960_engine.json` |
| Drone engines, 30 minutes at 0.7 | `20261130-161450_drone-26n-1280-conf07-30min_detect` and `20261130-164831_drone-26s-960-conf07-30min_detect` |
| Drone engines, 70-second trials at 0.3 | `20261130-154137_drone-26n-1280-trial70_detect` and `20261130-154316_drone-26s-960-trial70_detect` |
| `yolo26n_1280`, stopped run at 0.3 | `20261130-154500_drone-26n-1280-30min_detect` |

Saved frames and clips, including the two radiator false alarms, are only on the
Jetson and are not in Git.
