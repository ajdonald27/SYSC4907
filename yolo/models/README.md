# Drone detector models

Weights and TensorRT engines go in this folder. Git ignores everything here
except this file.

Trained on DUT Anti-UAV (one class, `UAV`), 100 epochs, seed 42. Scores are on
the DUT validation set, not on footage from our camera.

| File | imgsz | mAP50-95 | Small-drone recall | SHA-256 |
|------|-------|----------|--------------------|---------|
| `yolo26n_1280.pt` | 1280 | 67.0 | 92.3 % | `7df2a27bae172fcc9ea7fb809eb7c986008889bf46dba75954f7aa30addebd2d` |
| `yolo26s_960.pt` | 960 | 67.2 | 92.1 % | `fe35d14bb8ba71efcf9526a9b1607968bca58058ff7f291552e33534ffbf6574` |
| `yolo26n_960.pt` | 960 | 65.5 | 90.1 % | `845f8c3793f7a94757f00bfebf251e3e711c8f723f895be3864005a897c0006e` |

Small-drone recall: drones under 16 px with the frame scaled to 640, at 0.05
false alarms per image.

## Use on the Jetson

From `yolo/`, build an engine at the size in the table:

    .venv/bin/yolo export model=models/yolo26n_1280.pt format=engine quantize=16 imgsz=1280 device=0

Then run it with the matching config, which sets the engine, `imgsz`, 30 fps and
`conf: 0.7`:

    .venv/bin/python -m yolo_stream --config config/drone_26n_1280_30fps.yaml

For `yolo26s_960`, build with `imgsz=960` and use
`config/drone_26s_960_30fps.yaml`.

Results on the Jetson (2026-11-30, 25W mode):

| Engine | mAP50-95 (DUT validation) | Average frame rate, 30 min at 30 fps requested | Mean processing per frame |
|--------|---------------------------|------------------------------------------------|---------------------------|
| `yolo26n_1280` | 66.1 | 30.00 fps | 30.2 ms |
| `yolo26s_960` | 66.5 | 29.98 fps | 31.9 ms |

Use `yolo26n_1280` for now: it has more time to spare. `yolo26n_960` is the
fallback. It has no engine and was not tested on the Jetson, because both
candidates held 30 fps.

At `conf: 0.3`, both models gave detections in a room where we assume there was
no drone. `conf: 0.7` nearly removed them in that one scene, but it has not been
tested on a real drone. Tune it on our own footage. Details are in
[hardware_limits.md](../docs/hardware_limits.md#result-3-trained-drone-detectors).
