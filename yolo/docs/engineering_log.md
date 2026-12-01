# Engineering log

All times are local (EST) on the Jetson. Experiment folders are under
[`../experiments/`](../experiments/). Numbers are copied from the files named
next to them; nothing here is estimated.

## 2026-11-23

### 22:18 - Environment survey

Commands: `cat /etc/nv_tegra_release`, `uname -r`, `dpkg -l | grep …`,
`gst-inspect-1.0 <element>`, `python3 -c "import gi …"`.

| Item | Finding |
|------|---------|
| Platform | L4T R36.4.7, kernel 5.15.148-tegra, Python 3.10.12, 7.4 GB RAM, power mode 25W |
| CUDA / cuDNN / TensorRT | CUDA 12.6, cuDNN 9.3.0, TensorRT 10.3.0 (apt, with `python3-libnvinfer`) |
| GStreamer | 1.20.3; `nvarguscamerasrc`, `nvvidconv`, `appsrc`, `appsink`, `rtph264pay` present |
| H.264 encoders | `nvv4l2h264enc` and `nvv4l2h265enc` **not installed**; `x264enc` and `openh264enc` present |
| System OpenCV | 4.8.0 with GStreamer support |
| Missing | `pip`, `venv`, PyTorch, Ultralytics, GstRtspServer bindings (`Namespace GstRtspServer not available`) |

Decision: software encoding with `x264enc`. Capture and RTSP through PyGObject
rather than OpenCV, because Ultralytics installs a PyPI OpenCV wheel without
GStreamer support.

Documentation read: Ultralytics Jetson guide and YOLO26 model page. Taken from
them: PyTorch 2.10.0 / torchvision 0.25.0 wheels for JetPack 6 from the
Ultralytics assets release, cuDSS as a required extra library, `yolo26n.pt` as
the pretrained detection weight, TensorRT engines are device-specific.

### 22:25 - Dependency installation

- An attempt to install tools into the home directory without `sudo` (a
  standalone `uv` binary and unpacked `.deb` files) was blocked by the session's
  permission policy. Not pursued further.
- 22:34 - Andrew installed the system packages:
  `sudo apt install python3-pip python3-venv gir1.2-gst-rtsp-server-1.0 libgstrtspserver-1.0-0`.
  No existing JetPack package was changed (checked in `/var/log/dpkg.log`).
- 22:35 - `python3 -m venv --system-site-packages .venv`, then the two PyTorch
  wheels and `pip install ultralytics`. The install took about 35 minutes; the
  SD card was the bottleneck (60 % I/O wait in `top`).
- Andrew installed cuDSS 0.7.1 following the Ultralytics guide.
- 23:10 - Result: torch 2.10.0 with `cuda=True` (device "Orin"), torchvision
  0.25.0, ultralytics 8.4.218, numpy 2.2.6 and opencv-python 5.1.0 inside the
  venv; system `gi` and `tensorrt` 10.3.0 still importable from it.

### 22:32 - Unit tests

`python3 -m unittest discover -s tests -t .`: 40 tests. One failure in my own
test (it sampled a pixel that the status line covers); fixed the test. After the
RTSP packages were installed the RTSP round-trip test stopped being skipped and
passed. 40/40 pass with both the system Python and the venv.

### 22:35 - First camera run, raw mode

`python3 -m yolo_stream --raw --duration 25 --label camera-raw`, with
`scripts/record_stream.sh` as viewer.
Folder: `20261123-223513_camera-raw_raw`.

- Camera opened, 720p stream recorded (2.8 MB, 9.9 s), exit code 0.
- Processed rate 13.0 fps, below the 15 fps nominal. This run overlapped the
  pip install, so the number is not representative. Root causes were found
  later (23:17). Raw mode was re-measured at the end of the session.

### 22:36 - Error: Argus stops creating capture sessions

A throwaway timing script of mine raised an exception and exited without
setting the capture pipeline to `NULL`. Afterwards:

```
(Argus) Error Timeout: … ClientSocketManager.cpp, function send()
… gstnvarguscamerasrc.cpp, execute:805 Failed to create CaptureSession
```

and a plain `gst-launch-1.0 nvarguscamerasrc … ! fakesink` hung. I could not
restart the daemon (no `sudo`). At 22:42 the same `gst-launch` test worked
again without a restart.

Lessons applied: the application always sets the capture pipeline to `NULL` in a
`finally` block; the README warns against `kill -9`; the capture module's
error path was confirmed to report this failure ("capture pipeline reached end
of stream") instead of hanging.

### 23:11 - Error: camera fails when the model is loaded first

`.venv/bin/python -m yolo_stream --duration 40 --label detect-first`
Folder: `20261123-231133_detect-first_detect` (kept as the failure record).

```
gstnvarguscamerasrc.cpp, execute:805 Failed to create CaptureSession
RuntimeError: capture failed: capture pipeline reached end of stream
```

`journalctl -u nvargus-daemon` showed
`SCF: Error InsufficientMemory … CaptureServiceDeviceViCsi.cpp, function open()`.
`/proc/meminfo` right after: `CmaFree: 25996 kB` of `CmaTotal: 262144 kB`,
while 5.4 GB of ordinary memory was available. The camera worked standalone
seconds later.

Fix: open the camera before loading the model (`app.py`). Retest at 23:13
passed and all nine later detection runs started cleanly.
I did not prove the mechanism; "CUDA initialisation leaves too little
contiguous memory for the CSI capture buffers" is my interpretation of the two
log lines above.

Also fixed here: Ultralytics 8.4.218 warns that `half` is deprecated in favour
of `quantize`; the detector now passes `quantize=16` only when `model.half` is
true.

### 23:13 - First successful detection run

Folder: `20261123-231308_detect-first_detect`.

- YOLO26n on CUDA, boxes drawn, stream recorded by a local viewer
  (`stream_sample.mp4`: 1280×720, 15/1 fps, 11.9 s), exit code 0.
- Inference 48.0 ms mean (this is the whole `predict()` call: preprocessing,
  model, postprocessing).
- Reported 13.54 fps with dips in individual 5 s intervals (6.6, 13.3, 14.2).
- Scene: the camera was looking at the underside of a desk at night. The only
  detections were low-confidence false positives, e.g. `bed 0.26` on a plastic
  bag (`samples/frame_004_t0032.1s.jpg`). This shows the overlay path works; it
  says nothing about detection quality.

### 23:14–23:19 - Finding the frame-rate dips

Added timing for the wait on the frame buffer, the capture-to-push age, and
the interval between processed frames.

| Observation | Evidence | Fix |
|-------------|----------|-----|
| The loop never waits for the camera (max 0.6 ms) and inference never exceeds the frame period by much (max 69 ms) | `20261123-231445_detect-timing_detect/metrics.json` | - |
| Summary frame rate was diluted by camera teardown time (elapsed was read after shutdown) | 369 frames at 25.15 s, but only 408 at "30.15 s" | Stop the metrics clock when the loop ends |
| Dips line up with sample-image saves at 2, 12, 22 s | 13.33 fps in the 10–15 s interval | Write samples on a background thread |
| One 1625 ms gap between frames at the first statistics write | ad-hoc 20 s run printing `loop_interval` values over 90 ms: `[(75, 1625)]` | Write CSV rows and the log file on background threads too |

Retest (ad-hoc 30 s run): no interval over 90 ms, `loop_interval` max 76.2 ms,
15.0 fps. Conclusion: any file write from the processing thread can stall for
0.5–1.6 s on this SD card, so the loop now does no file I/O.

### 23:21 - Reconnect and shutdown test

`scripts/test_reconnect_shutdown.sh`
Folder: `20261123-232114_reconnect-shutdown_detect` (`reconnect_shutdown.txt`).

- Three viewers in sequence: first decoded frame after 0.11 s, 0.12 s, 0.13 s;
  119–120 frames each in 8 s. `run.log` shows three media sessions.
- SIGINT to exit: 3.34 s, exit code 0. Camera reopened immediately afterwards
  with `gst-launch-1.0` (30 frames).
- The first attempt at this script reported "exit code 127" because `wait` ran
  inside a pipe subshell. That was a script bug, fixed; the first folder was
  discarded and the test rerun.

### 23:22 - Five-minute sustained run

`scripts/test_sustained.sh 300`
Folder: `20261123-232211_sustained_detect`. Git commit `d890101`, no
uncommitted changes.

| Measure | Value | Source |
|---------|-------|--------|
| Duration | 300.0 s | `metrics.json` |
| Frames captured / processed | 9002 / 4500 | `metrics.json` |
| Processed frame rate | 15.0 fps; per-5 s interval min 14.96, max 15.06 | `metrics.json`, `metrics.csv` |
| Frames dropped at buffer | 4502 (by design: 30 fps in, 15 fps out) | `metrics.json` |
| RTSP pushes refused | 0 | `metrics.json` |
| Inference | mean 45.9 ms, p50 45.9, p95 50.1, max 69.2 | `metrics.json` |
| Capture-to-push age | mean 63.5 ms, p95 80.5, max 91.6 | `metrics.json` |
| Viewer | first frame 0.12 s, 4125 frames in 275 s, 15.0 fps, no error | `viewer.json` |
| Errors or warnings in log | 0 | `run.log` |
| Exit | "duration reached", code 0 | `metrics.json` |
| Temperature | tj 47.6 °C at start, 49.6 °C at end | `tegrastats.log` |

Detections during this run (3490 boxes on 2731 frames) are again false
positives on a static scene with no COCO objects in it.

### 23:28 - TensorRT export

`.venv/bin/yolo export model=yolo26n.pt format=engine quantize=16 imgsz=640 device=0`

- First attempt failed: Ultralytics tried to auto-install
  `onnxruntime-gpu[cuda]`, which has no PyPI build for this platform
  (`No matching distribution found`), so `onnx` was not installed either
  (`No module named 'onnx'`).
- Fix: `.venv/bin/pip install "onnx>=1.12.0,<2.0.0" "onnxslim>=0.1.71"` plus the
  Jetson `onnxruntime_gpu-1.23.0` wheel named in the Ultralytics Jetson guide.
  Installed onnx 1.23.2, onnxslim 0.1.99, onnxruntime-gpu 1.23.0. System
  TensorRT 10.3.0 was used for the build and was not modified.
- Second attempt succeeded: engine built in 564 s (682 s including ONNX
  export), `yolo26n.engine`, 8.0 MB.

### 23:41 - TensorRT FP16 run (two minutes)

`scripts/test_sustained.sh 120 --weights yolo26n.engine`
Folder: `20261123-234154_trt-fp16_detect` (renamed from `…_sustained_detect`
so it is not confused with the five-minute run).

| Measure | PyTorch FP32 (5 min) | TensorRT FP16 (2 min) |
|---------|----------------------|-----------------------|
| Inference mean / p95 / max | 45.9 / 50.1 / 69.2 ms | 20.4 / 24.0 / 51.8 ms |
| Capture-to-push age mean / p95 | 63.5 / 80.5 ms | 38.5 / 56.1 ms |
| Processed frame rate | 15.0 fps | 15.0 fps |
| Refused pushes, exit code | 0, 0 | 0, 0 |

Both figures include Python pre- and post-processing. No accuracy comparison
between the two was made.

### 23:44 - Raw mode re-measured

A rerun of raw mode again showed 13.4 fps with 26.7 fps "captured". Cause: in
raw mode there is no model load, so the metrics clock started about 3 s before
the sensor delivered its first frame. Fix: wait for the first frame before
starting the clock (`App._wait_for_first_frame`). The run with the wrong clock
was discarded.

Retest, folder `20261123-234529_camera-raw_raw`: 900 frames captured and 450
processed in 30.0 s (30.0 / 15.0 fps), exit code 0.

### Next actions

1. Open the stream in VLC on the Mac and record the result (test T8), then
   measure latency (T9).
2. Put a person or known object in front of the camera and confirm correct
   boxes and picture orientation (T4).
3. Decide whether the TensorRT engine becomes the default, after a five-minute
   run with it.
4. Have the proposed performance targets reviewed.
5. Later milestones: drone weights, tracking, radar integration.

## 2026-11-24

### 00:03 - VLC on the Mac

- Direct to `192.168.102.51` and to the Tailscale address `100.95.175.87`:
  `live555 demux error: Failed to connect`. On the Jetson, `ss -ltn` showed the
  server listening on `0.0.0.0:8554`, `scripts/rtsp_probe.py` decoded the
  stream through both addresses, and `run.log` showed no attempt from the Mac.
  `tailscale status` showed the Mac on a 10.0.0.x network, which explains the
  Wi-Fi address. Why port 8554 is unreachable over Tailscale while SSH works
  was not determined (candidates: a Tailscale ACL, macOS blocking VLC).
- Workaround: `LocalForward 8554 localhost:8554` in the Mac's SSH config, then
  `VLC --rtsp-tcp rtsp://localhost:8554/detections`. Andrew saw the annotated
  stream; the log shows an 83 s viewer session (00:15:26–00:16:49) in
  `20261124-001443_mac-vlc_detect`.
- 00:13 - the session running the stream restarted and the application received
  SIGTERM; it exited with code 0 (`20261124-000844_mac-vlc_detect/run.log`).
- A 20-minute run before that (`20261123-234719_mac-vlc_detect`) processed
  17998 frames in 1200 s (15.0 fps), exit code 0, with no viewer for most of it.

### 00:17 - Picture upside down

Seen in VLC. Changed the default `camera.flip_method` from 2 to 0 (code,
`config/default.yaml`, test, README). The value 2 came from the `nv3dsink`
preview command. Retest: `20261124-001754_mac-vlc_detect` samples are upright
(printed text reads normally).

### 00:19 - One more frame-rate dip

In `20261124-001754_mac-vlc_detect/metrics.csv` the 5–10 s interval shows
12.09 fps. In this run the console output was redirected to a file on the SD
card, and console logging was still written directly from the processing
thread. Console logging now goes through a queue as well (`__main__.py`). This
cause is assumed from the earlier stall findings; it has not been confirmed by
a rerun with redirected output.

### Next actions

1. Find out why port 8554 is blocked between the Mac and the Jetson, or accept
   the SSH tunnel as the viewing method.
2. Finish T8 (screenshot, 60 s, reopen from the Mac), then T9 (latency) and T4
   (known object).
3. Rerun with output redirected to a file to confirm the console-logging fix.

### 00:21 - Confidence threshold raised to 0.7

Requested by Andrew after viewing the stream: at 0.25 most boxes were weak
guesses (`dining table 0.26`, `keyboard 0.32`). Default `model.conf` changed
from 0.25 to 0.7 (code, `config/default.yaml`, README). Stream restarted:
`20261124-002126_mac-vlc_detect`, `model.json` records `conf: 0.7`.

This run uses the queued console logging with output redirected to a file. Its
first three intervals read 15.06, 15.0 and 15.0 fps, where the previous run
dipped to 12.09. That is consistent with the fix but is one short observation.

All earlier experiment folders were recorded with `conf: 0.25` and
`flip_method: 2`; each folder's `config.yaml` has the values it ran with.

### 00:23 - 30 fps with the TensorRT engine (two minutes)

Question from Andrew: is the frame rate limited by the hardware? The 15 fps
figure is the configured `stream.fps`. Test:
`scripts/test_sustained.sh 120 --config config/trt_30fps.yaml --label trt-30fps`
Folder: `20261124-002311_trt-30fps_detect`.

| Measure | Value |
|---------|-------|
| Frames captured / processed | 3601 / 3600 in 120.0 s (30.0 fps); 1 dropped at the buffer |
| Per-5 s interval frame rate | min 29.98, max 30.06 (23 intervals) |
| Inference | mean 19.9 ms, p95 22.5 ms, max 26.4 ms |
| Capture-to-push age | mean 33.8 ms, p95 52.4 ms |
| Interval between frames | mean 33.3 ms, max 51.6 ms |
| Viewer | 2850 frames decoded in 95 s, 30.0 fps, no error |
| Refused pushes, exit code | 0, 0 |
| CPU, GPU, temperature | about 35–40 % per core while a viewer was decoding on the Jetson, GR3D up to 70 %, tj 50.1 °C (`tegrastats.log`) |

No boxes were drawn in this run (threshold 0.7, static scene), so overlay cost
with many boxes at 30 fps was not exercised. Two minutes only; the default
configuration remains 15 fps with the `.pt` weights. `test_sustained.sh` was
changed so its duration argument overrides a config file's value.

### 09:25 to 10:02 - Hardware limits: larger models and higher frame rates

Question from Andrew: can the Jetson run yolo26s, and is 30 fps the limit?
All figures below are in the 25W power mode (CPU capped at 1344 MHz, GPU at
918 MHz). `MAXN_SUPER` exists on this board but needs sudo and was not tested.

Exported `yolo26s.engine` (11 min) and `yolo26m.engine` (13 min), FP16, imgsz 640.

Model alone, one 1280x720 frame, 300 calls, no camera or encoder
(`scripts/bench_models.py`, results in `20261124-limits_bench/bench_25W.json`):

| Weights | Mean per call | Max rate |
|---------|---------------|----------|
| yolo26n.engine | 15.7 ms | 63.8 fps |
| yolo26s.engine | 17.1 ms | 58.4 fps |
| yolo26m.engine | 18.8 ms | 53.1 fps |
| yolo26n.pt | 41.8 ms | 23.9 fps |
| yolo26s.pt | 38.4 ms | 26.1 fps |

Full pipeline (camera, model, overlay, x264, one viewer), 70 s each,
`scripts/test_sustained.sh 70 --config ... --weights ...`:

| Run | Requested | Processed | Dropped at buffer | Inference mean | GPU mean | Peak power | Peak tj |
|-----|-----------|-----------|-------------------|----------------|----------|------------|---------|
| `20261124-095518_limits-s-30fps_detect` | 30 | 29.9 fps | 4 of 2100 | 26.6 ms | 57 % | 9.3 W | 50.0 C |
| `20261124-095648_limits-m-30fps_detect` | 30 | 30.0 fps | 3 of 2101 | 26.5 ms | 43 % | 11.1 W | 53.2 C |
| `20261124-095813_limits-n-60fps_detect` | 60 | 48.3 fps | 818 of 4198 | 19.5 ms | 64 % | 9.6 W | 52.5 C |
| `20261124-095938_limits-s-60fps_detect` | 60 | 45.2 fps | 1037 of 4200 | 20.9 ms | 62 % | 10.6 W | 53.4 C |
| `20261124-100103_limits-m-60fps_detect` | 60 | 41.1 fps | 1320 of 4200 | 23.1 ms | 64 % | 15.3 W | 58.0 C |

Findings:

- yolo26s and yolo26m both hold 30 fps end to end.
- 30 fps is not the limit. With the camera in its 60 fps mode the pipeline
  reached 48 (n), 45 (s) and 41 (m) fps. No model reached 60.
- The camera offers 1920x1080 at 60 fps and 3840x2160 at 30 fps
  (`v4l2-ctl --list-formats-ext`), so 60 fps is the sensor ceiling here.
- Model size changes the per-frame time little (n to m adds about 4 ms), so
  most of the time per frame is a fixed cost and not the network itself.
  Which part of that cost dominates was not measured.
- Inference is slower at 30 fps (26.6 ms) than at 60 fps (20.9 ms) for the same
  yolo26s engine. Clock scaling under light load is the suspected cause; not confirmed.
- RAM peaked at 3.66 of 7.6 GB.
- `nvv4l2h264enc` is not installed, so H.264 encoding runs on the CPU (x264).

Not tested: `MAXN_SUPER` mode, yolo26l/x, imgsz above 640, runs longer than
70 s (thermal steady state), scenes with many boxes.

### 10:10 to 12:11 - Offline accuracy on COCO val2017

The scene in front of the camera is a static desk with no detectable objects,
and was almost dark during the 09:55 limit runs (sample frames are mostly
sensor noise). Accuracy therefore has to come from recorded data.

Setup: COCO val2017 (5000 images) under `datasets/coco` (git-ignored), new
`scripts/eval_coco.py`. Error on first run: `ImportError:
numpy.core.multiarray failed to import` from the system matplotlib, which is
built for NumPy 1. Fix: `.venv/bin/pip install --ignore-installed --no-deps
"matplotlib>=3.8" contourpy kiwisolver cycler fonttools pyparsing`.

The Claude Code session dropped twice while the 800 MB archive was unzipped to
the SD card. The Jetson did not reboot (uptime unchanged) and was at 43 C.
Suspected cause: SD-card write stall; not confirmed.

Result, FP16 engines, imgsz 640, batch 1, 25W mode
(`20261124-coco-eval/coco_val_640_25W.json`):

| Engine | mAP50-95 | mAP50 | Precision at conf 0.7 | Recall at conf 0.7 | Inference per image |
|--------|----------|-------|-----------------------|--------------------|---------------------|
| yolo26n | 0.403 | 0.562 | 0.926 | 0.264 | 13.0 ms |
| yolo26s | 0.480 | 0.649 | 0.904 | 0.372 | 18.9 ms |
| yolo26m | 0.527 | 0.702 | 0.917 | 0.430 | 23.5 ms |

- mAP is within 0.01 of the figures Ultralytics publishes for these models, so
  the FP16 engines and the evaluation are behaving as expected.
- At the stream's 0.7 threshold every model is about 90 % precise but finds
  only 26 to 43 % of labelled objects (IoU 0.5, mean over 80 classes).
- These are COCO classes and COCO images. They rank the models; they do not
  predict accuracy on the project's own target, range or lighting.

Not done: imgsz 960 and 1280 (each needs a new engine export), per-class
results (for example person and car only), AP by object size.

### 13:40 - Person and car breakdown, confidence sweep

`scripts/eval_coco.py` gained `--classes` and `--sweep`. One validation run
gives precision and recall at every confidence. Full 5000 images, imgsz 640,
`20261124-coco-eval/coco_val_640_25W_person_car.json`.

AP50-95 per class:

| Engine | person | car |
|--------|--------|-----|
| yolo26n | 0.518 | 0.370 |
| yolo26s | 0.596 | 0.469 |
| yolo26m | 0.631 | 0.521 |

Precision / recall in percent (IoU 0.5) by confidence threshold:

| Class | Engine | 0.3 | 0.4 | 0.5 | 0.7 |
|-------|--------|-----|-----|-----|-----|
| person | yolo26n | 85 / 63 | 90 / 57 | 94 / 51 | 97 / 35 |
| person | yolo26s | 82 / 73 | 89 / 68 | 93 / 62 | 97 / 46 |
| person | yolo26m | 82 / 77 | 88 / 72 | 92 / 67 | 96 / 52 |
| car | yolo26n | 78 / 47 | 85 / 39 | 90 / 32 | 96 / 18 |
| car | yolo26s | 75 / 61 | 82 / 55 | 88 / 49 | 96 / 32 |
| car | yolo26m | 75 / 68 | 82 / 62 | 87 / 55 | 94 / 38 |

The best-F1 confidence is between 0.23 and 0.33 for every model and class.
The current default of 0.7 gives up roughly a third of the person detections
and half of the car detections that 0.4 would keep, for 6 to 14 points of
precision. The default was not changed: the right value depends on how false
alarms and misses are weighted, and on the radar check, which is not decided.
These are per-image figures on COCO photos; a target seen over many video
frames has more than one chance to be detected.

### 13:44 to 15:59 - Input size 960 and 1280

Exported n, s and m at imgsz 960 and 1280 (FP16, 11 to 19 min each, saved as
`yolo26n_960.engine` and so on). Each was evaluated on COCO val2017 at its own
size and timed on one 1280x720 frame with `scripts/bench_models.py`. 25W mode.
Files: `20261124-coco-eval/coco_val_{960,1280}_25W_person_car.json`,
`bench_{960,1280}_25W.json`.

| Engine | imgsz | mAP50-95 | person AP | car AP | Per call | Max rate (model alone) |
|--------|-------|----------|-----------|--------|----------|------------------------|
| yolo26n | 640 | 0.403 | 0.518 | 0.370 | 15.7 ms | 63.8 fps |
| yolo26n | 960 | 0.391 | 0.535 | 0.423 | 21.1 ms | 47.5 fps |
| yolo26n | 1280 | 0.331 | 0.480 | 0.434 | 22.0 ms | 45.6 fps |
| yolo26s | 640 | 0.480 | 0.596 | 0.469 | 17.1 ms | 58.4 fps |
| yolo26s | 960 | 0.452 | 0.592 | 0.506 | 24.5 ms | 40.8 fps |
| yolo26s | 1280 | 0.383 | 0.533 | 0.499 | 33.1 ms | 30.2 fps |
| yolo26m | 640 | 0.527 | 0.631 | 0.521 | 18.8 ms | 53.1 fps |
| yolo26m | 960 | 0.465 | 0.588 | 0.541 | 37.1 ms | 26.9 fps |
| yolo26m | 1280 | 0.387 | 0.498 | 0.524 | 61.3 ms | 16.3 fps |

- Speed: the model-alone rate is an upper bound; the full pipeline was 15 to
  25 % slower at 640. yolo26m at 960 and anything at 1280 except yolo26n
  cannot hold 30 fps. The pipeline was not run at 960 or 1280.
- Accuracy on COCO falls as the input grows. COCO photos are about 640 pixels
  wide, so 960 and 1280 enlarge them and objects become bigger than the sizes
  the models were trained on. Car AP, a class with many small instances, rises
  at 960; person AP falls.
- This does not show that a larger input hurts on the camera. The camera frame
  is 1280x720 or 1920x1080, where a larger input keeps real detail instead of
  enlarging. That question needs footage from the camera with the target at
  range; it is still open.

## 2026-11-30

### 14:00 to 15:40 - Drone engines built and validated

Start time is approximate. Branch `yolo-drone-rtsp`. The SHA-256 of all three
`.pt` files matched `models/README.md`, and `datasets/dut` had 2600 images and
2600 labels. `check_env.sh` run with the system Python listed `torch` and
`ultralytics` as missing. With `PYTHON=.venv/bin/python` the only missing item
was `nvv4l2h264enc`, as expected on this board.

Both engines were exported one after the other with
`format=engine quantize=16 device=0`: `yolo26n_1280` at imgsz 1280 (863.6 s) and
`yolo26s_960` at imgsz 960 (865.6 s).

Each engine was validated on the 2600 DUT validation images with batch 1
(`20261130-dut-eval/`):

| Engine | mAP50-95 | Server | mAP50 | Precision / recall at best F1 |
|--------|----------|--------|-------|-------------------------------|
| yolo26n_1280 | 66.13 | 67.0 | 95.1 | 97.6 / 92.4 % |
| yolo26s_960 | 66.47 | 67.2 | 95.5 | 98.1 / 92.9 % |

- Both are less than 1 point below the server, so the `.pt` files were not
  validated and the cause of the drop is not known.
- The `yolo26n_1280` run logged one `NMS time limit` warning. The
  Ultralytics code saves each image's detections before it checks the time, so
  with batch 1 no detections were lost.

### 15:41 to 16:11 - 70-second trials and a stopped run at threshold 0.3

New configs: `config/drone_26n_1280_30fps.yaml` and
`config/drone_26s_960_30fps.yaml`. They set `stream.fps: 30` because a config
file does not build on another one and the default is 15.

| Run | Average fps | Inference mean / p95 | Dropped | Frames with a detection |
|-----|-------------|----------------------|---------|-------------------------|
| yolo26n_1280, 70 s | 29.87 | 29.0 / 31.7 ms | 10 of 2101 | 68 of 2091 (3.3 %) |
| yolo26s_960, 70 s | 29.40 | 31.4 / 35.1 ms | 43 of 2102 | 437 of 2059 (21.2 %) |
| yolo26n_1280, stopped after 1546 s | 29.98 | 28.9 / 30.0 ms | 40 of 46402 | 341 of 46362 (0.74 %) |

- The scene was still: a wall, a door frame and a radiator. We assume there was
  no drone in view. Two saved frames from the `yolo26s_960` trial show a box on
  the shiny top edge of the radiator, with scores of 0.40 and 0.51. The cause of
  the other detections is not known.
- Andrew asked for a threshold of 0.7 and a restart, so the first long run was
  stopped with SIGINT (exit code 0). Its viewer was stopped early, so its
  `viewer.json` is empty. Both configs were changed from 0.3 to 0.7. The
  70-second trials were not repeated.

### 16:14 to 17:19 - 30-minute runs at threshold 0.7

`scripts/test_sustained.sh 1830` was run once per config, with a 3-minute pause
before each run, in 25W mode. The viewer watched for 1805 s.

| Measure | yolo26n_1280 | yolo26s_960 |
|---------|--------------|-------------|
| Average fps / lowest 5-second reading | 30.00 / 29.49 | 29.98 / 29.17 |
| Inference mean / p95 / max | 28.7 / 29.8 / 49.7 ms | 30.4 / 31.3 / 59.3 ms |
| Processing per frame, mean | 30.2 ms | 31.9 ms |
| Dropped at the buffer | 23 of 54915 | 51 of 54914 |
| Temperature, start / peak | 47.3 / 57.8 C | 47.7 / 57.8 C |
| Power, mean / peak | 11.0 / 11.5 W | 11.1 / 11.5 W |
| Peak memory, whole system | 3362 MB | 3383 MB |
| Frames with a detection | 0 of 54892 | 1 of 54863 |

- Inference did not slow down as the board warmed up. Average system memory use
  rose by about 100 MB between the first and last 5 minutes of both runs; the
  cause is not known.
- It is not known why `yolo26s_960` did better than in its 70-second trial.
- `yolo26n_960` was not tested, because both candidates held 30 fps.
- Folders: `20261130-161450_drone-26n-1280-conf07-30min_detect` and
  `20261130-164831_drone-26s-960-conf07-30min_detect`.

Decision: use `yolo26n_1280` with a threshold of 0.7 for now. Andrew was
satisfied with these tests, so no further speed tests were run. The automated
tests were run again and passed (40 of 40).

Not tested: a real drone, people or movement in view, other rooms, radar and
fusion running, rates above 30 fps, and `MAXN_SUPER` mode.

### Next actions

1. Record and label footage with and without a drone at 5 to 15 m, then choose
   the model and threshold (T12).
2. Finish T4, T8 and T9.
3. Agree performance targets for 30 fps and have all targets reviewed.
4. Repeat the 30-minute run with radar and fusion running.
