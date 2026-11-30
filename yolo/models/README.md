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

Then set `model.weights: models/yolo26n_1280.engine` and `model.imgsz: 1280` in
the config. The default `conf` of 0.7 was chosen for the COCO model; start near
0.3 and tune on our own footage. Neither 960 nor 1280 has been timed in the full
pipeline yet.
