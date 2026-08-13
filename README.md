# Dynamic Aerial Grasping — Perception and Safety Qualification Build

Phase 1 is a demonstration-ready perception system that treats a laptop webcam
as a simulated UAV camera. It detects common objects with a pretrained
Ultralytics YOLO model, predicts monocular depth with the official pretrained
Depth Anything V2 Small indoor metric model, fuses detections with per-object
depth in metres, and displays a clean RGB measurement dashboard in real time.

No model training is performed.

The qualification extension also provides pretrained instance segmentation,
persistent ByteTrack object IDs, camera-coordinate `X/Y/Z` localization,
temporal depth stabilization, obstacle-risk scoring, and perception-level
avoidance advisories. These advisories are not flight commands; they are a
tested perception interface for a future PX4/ROS 2 controller.

The complete current-hardware build additionally includes click-to-select
targets, relative velocity and time-to-collision, graspability scoring, a
segmentation-interior grasp point, mask orientation, optional support-plane
geometry, image-quality monitoring, optional
flip-consistency depth uncertainty, a mission state machine, synchronized
session recording/replay, and OpenVINO/ONNX detector export.

Per-object fusion uses foreground-aware depth-layer selection rather than the
median of the entire bounding box. This prevents the wall or floor visible
through sparse objects such as ladders, chairs, and plants from dominating the
reported distance.

> **Accuracy limitation:** Displayed values are estimated metres from a
> monocular webcam. The current build does not use manual distance calibration.
> It fuses Depth Anything V2 metric depth with camera intrinsics and object
> geometry priors. This is stronger than raw monocular depth at close range,
> but it is still not a certified physical range sensor.

## Architecture

```text
WebcamVideoSource (RGB)
          |
          +----------> Pretrained YOLO11s-Seg / YOLO11n-Seg + ByteTrack
          |                         |
          +----------> Depth Anything V2 Small indoor metric depth
                                    |
                    Metric depth + pinhole geometry fusion
                                    |
                     RGB dashboard + console distance logs
```

The pipeline depends only on the `VideoSource` interface. Replacing
`WebcamVideoSource` in `main.py` with a drone, RTSP, GStreamer, or ROS 2 source
does not require changes to detection, depth, fusion, or visualization.

The extended live path is:

```text
Laptop RGB camera
  -> intrinsic undistortion
  -> YOLO11 instance segmentation + ByteTrack IDs
  -> Depth Anything V2 indoor metric depth
  -> object-mask RGB/depth fusion
  -> boardless distance estimation using K matrix + object-size priors
  -> camera-coordinate X/Y/Z localization
  -> per-ID temporal stabilization
  -> obstacle corridor risk + avoidance advisory
  -> live dashboard + console distance logs + optional CSV telemetry
```

## Project layout

```text
RGBD_Aerial_System/
├── .venv/                         Python 3.10 environment
├── checkpoints/
│   ├── depth_anything_v2_vits.pth
│   └── depth_anything_v2_metric_hypersim_vits.pth
├── depth_anything_v2/             Unmodified official repository clone
├── models/                        Automatically downloaded YOLO weights
├── src/
│   ├── __init__.py
│   ├── camera.py
│   ├── depth_estimator.py
│   ├── fusion.py
│   ├── utils.py
│   ├── visualization.py
│   └── yolo_detector.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Requirements:

- Windows 10/11
- Python 3.10 available through the Windows Python launcher
- Git
- A webcam
- Internet access for the initial repository, checkpoint, and YOLO downloads

From the directory that will contain the project:

```powershell
mkdir RGBD_Aerial_System
cd RGBD_Aerial_System
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
git clone https://github.com/DepthAnything/Depth-Anything-V2 depth_anything_v2
mkdir checkpoints
curl.exe -L --output checkpoints\depth_anything_v2_metric_hypersim_vits.pth https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth
pip install -r requirements.txt
```

Command Prompt activation:

```bat
.venv\Scripts\activate
```

PowerShell may require this one-time, current-process policy adjustment if
script activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run

Activate the Python 3.10 environment, then start the application:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

The first run prefers `yolo11s-seg.pt` for stronger masks and falls back to
`yolo11n-seg.pt`, detection-only YOLO11, or YOLOv8 weights if needed. Press **Q**
or **Escape** in the display window to quit.

## Boardless metric distance estimation

Manual distance calibration has been removed from the live application. The
runtime now estimates distance using three signals:

- Depth Anything V2 indoor metric depth from the object mask or inner box
- The camera intrinsic matrix `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`
- Pinhole geometry with class-size priors, especially shoulder-width geometry
  for close webcam person detection

At startup the app prints the camera matrix and rotation matrix. During the
run it prints object distance diagnostics once per second:

```text
DISTANCE frame=42 id=1 class=person final=0.58 m raw=1.82 m geo=0.51 m conf=87% method=close_person_geometry_fusion
```

For your 50-60 cm sitting test, use this command and watch the console:

```powershell
python main.py --profile balanced --confidence 0.30
```

The live window no longer shows the intensity/depth-map panel or the 3D layer
map. It shows the RGB frame, alignment grid, boxes, object labels, and a
right-side distance readout.

Useful options:

```powershell
python main.py --camera-index 1
python main.py --width 1280 --height 720
python main.py --confidence 0.45
python main.py --depth-size 280 --yolo-size 416
python main.py --depth-every 5 --detect-every 2
python main.py --near-threshold 2 --medium-threshold 5
python main.py --help
```

The application chooses a performance profile automatically. The balanced
profile favors distance stability with 640-pixel YOLO and 392-pixel metric
depth. The fast profile uses lower resolution and cached updates for weak CPUs.
Explicit CLI arguments override these defaults.

For maximum CPU speed:

```powershell
python main.py --yolo-size 320 --depth-size 140 --detect-every 3 --depth-every 8
```

For maximum quality (lower CPU FPS):

```powershell
python main.py --yolo-size 640 --depth-size 392 --detect-every 1 --depth-every 1
```

CUDA is selected automatically when PyTorch reports it available; otherwise
the application logs a warning and runs safely on CPU.

## Troubleshooting

- **Webcam unavailable:** Close Teams, Zoom, browser camera tabs, or other apps
  using the camera. Check Windows **Privacy & security > Camera**, or try
  `--camera-index 1`.
- **Checkpoint missing:** Follow the download command printed by the
  application. Confirm the file is named exactly
  `checkpoints\depth_anything_v2_metric_hypersim_vits.pth`.
- **No CUDA:** This is supported. CPU inference is slower but requires no code
  changes.
- **Slow display:** Increase `--depth-every` and `--detect-every`, or use the
  maximum-speed command above. The metric depth model is normally the largest
  CPU cost.
- **Distance consistently too large or small:** Check that the detected box
  tightly covers the visible object and that the camera is not tilted strongly.
  For real safety-critical ranging, use stereo, RGB-D, or LiDAR.

## Tracking, target selection, and avoidance advisories

Tracking and segmentation are enabled automatically. Labels include persistent
IDs such as `#3 bottle`. Select a grasp-target class so that other detections
remain obstacles:

```powershell
python main.py --target-class bottle
```

Alternatively, left-click any segmented object in the RGB panel. The selected
tracked instance receives a magenta target outline and grasp marker.
Right-click to clear it. The tracker estimates relative `Z` velocity and
time-to-collision (TTC); approaching obstacles can become critical before
crossing the fixed distance threshold.

People, vehicles, dogs, and cats are always treated as protected obstacles,
even if supplied as a target class. The central 50 percent of the frame is the
simulated forward-flight corridor. The analyzer produces `LOW`, `MEDIUM`,
`HIGH`, or `CRITICAL` risk and one of:

- `PATH CLEAR`
- `STEER LEFT`
- `STEER RIGHT`
- `HOLD / CLIMB`

These are perception advisories only. No actuator, MAVLink, or flight-controller
command is sent.

## Grasp analysis and mission state

For each segmented instance, the system computes:

- A graspability score from depth, detection, tracking, border, distance, and
  mask-interior clearance
- The safest 2D interior point using a distance transform
- Back-projected 3D grasp coordinates
- PCA mask orientation

The perception-only mission state is one of:

```text
SEARCH
TARGET ACQUIRED
TARGET VALIDATED
APPROACH RECOMMENDED
HOLD / REPLAN
GRASP POINT READY
```

No manipulator or flight command is issued.

## Runtime profiles and uncertainty

```powershell
# Best normal CPU demonstration
python main.py --profile balanced

# Highest interface FPS
python main.py --profile fast

# Maximum spatial quality, lower CPU FPS
python main.py --profile accurate

# Two depth passes and per-object uncertainty in metres
python main.py --profile fast --uncertainty

# Conservative enhancement when lighting quality is poor
python main.py --enhance-image
```

The dashboard reports brightness/contrast/blur quality and warns when input
conditions reduce reliability. Uncertainty mode uses original and
horizontally-flipped inference and therefore roughly doubles depth cost.

For a reproducible webcam benchmark or automated health check without opening
a window:

```powershell
python main.py --profile fast --headless --max-frames 100
```

The application prints measured end-to-end throughput when it exits. Normal
`python main.py` behavior remains interactive and unlimited.

## Support plane

If camera height and downward pitch are measured, enable independent
support-plane geometry:

```powershell
python main.py --camera-height 1.05 --camera-pitch 8
```

The target overlay shows geometric plane range, approximate object height, and
agreement with neural depth.

Record evidence for later analysis:

```powershell
python main.py --target-class bottle --telemetry runs\qualification_demo.csv
```

The CSV contains frame time, persistent ID, class, detection confidence, depth
confidence, boardless estimated distance, `X/Y/Z`, risk score, and advisory.

Record a deterministic visual/depth session:

```powershell
python main.py --target-class bottle --record-session runs\demo_session
```

Replay without loading either neural network:

```powershell
python replay.py runs\demo_session
```

The session contains RGB and dashboard MP4 files, compressed metric-depth
snapshots, and metadata. Combine `--record-session` with `--telemetry` for a
complete evidence package.

## CPU deployment export

The detector has been exported and verified with OpenVINO on the current Intel
CPU. The 320-pixel CPU profiles select it automatically when it is present. It
can also be selected explicitly with:

```powershell
python main.py --detector-model models\yolo11n-seg_openvino_model
```

Regenerate OpenVINO or ONNX artifacts:

```powershell
python optimize_models.py --format openvino --image-size 320
python optimize_models.py --format onnx --image-size 320
```

Depth Anything remains scheduled adaptively because it is the dominant CPU
cost. `--cpu-threads N` can be benchmarked for the target laptop.

## Camera intrinsic calibration

### Without a chessboard

The full pipeline works without an intrinsic profile and reports
`INTRINSICS APPROXIMATE`. To improve `X/Y` coordinates without a chessboard,
use a flat object with a known width. An A4 sheet held vertically has a
horizontal width of `0.210 m`.

Place the sheet perpendicular to the camera at exactly `0.50 m`, measured from
the webcam lens to the paper plane:

```powershell
python calibrate_known_object.py --object-width 0.210 --distance 0.50
```

Click the paper's left and right edges, then press **Space** to accept the
measurement. Repeat at least five times and press **S** to save. The median
focal estimate is stored in `camera_intrinsics.json`. This method estimates
focal length and principal centre but cannot model lens distortion, so the
chessboard method remains more complete.

### With a chessboard

Use the included
`calibration_chessboard_9x6.png` on another screen or print it without cropping.
The board has **9 by 6 inner corners** (10 by 7 squares). If printing, measure
one square and pass that physical size in metres.

Regenerate the board if needed:

```powershell
python generate_chessboard.py
```

Start calibration:

```powershell
python calibrate_camera.py --columns 9 --rows 6 --square-size 0.025
```

The application now captures automatically whenever it sees a sufficiently
different board position or tilt. Move the board slowly to the centre, four
corners, closer, farther, and several tilted angles. A green flash confirms
each accepted view. **Space** forces a capture when the board is detected;
press **C** after at least 12 views. Use `--manual-capture` only if automatic
capture is unwanted. The resulting
`camera_intrinsics.json` is loaded automatically. Frames are undistorted before
inference, and calibrated focal parameters are used for `X/Y/Z`
back-projection. Without this file, the dashboard explicitly reports
`INTRINSICS APPROXIMATE`.

## Reproducible validation

Run the complete camera, model, segmentation, tracking, depth, fusion,
localization, risk, and rendering validation:

```powershell
python validate_system.py
```

It writes `validation_report.json` with pass/fail status, environment details,
checkpoint SHA-256 hashes, camera results, inference timing, tracked IDs,
segmentation-mask counts, and synthetic safety tests.

Run the deterministic regression suite:

```powershell
python -m unittest discover -s tests -v
```

For held-out distance evaluation, copy `measurements_template.csv`, add
`actual_m` and `predicted_m` measurements, then run:

```powershell
python evaluate_accuracy.py my_measurements.csv --output-dir evaluation
```

The evaluator produces MAE, RMSE, relative error, bias, standard deviation,
maximum error, and a publication-ready accuracy plot.

## Drone integration

Implement `VideoSource.open()`, `VideoSource.read()`, and
`VideoSource.release()` in a new camera adapter. `read()` must return an
`H x W x 3` `uint8` RGB NumPy array. Inject that source in `main.py`; every
downstream module remains unchanged. A future real drone can replace boardless
priors with stereo, RGB-D, LiDAR, or calibrated onboard camera geometry.

## Future phases (not implemented)

- **Current qualification extension:** perception-level object tracking,
  obstacle risk, and avoidance advisories
- **Phase 3:** physical drone integration, MAVLink, PX4, ROS 2, and flight
  telemetry
- **Phase 4:** grasp-point estimation, 6DoF pose estimation, manipulator
  control, and trajectory planning

The repository contains the complete Phase 1 perception pipeline plus a
perception-only Phase 2 qualification extension. Physical flight control,
autonomous motion, and manipulation are not implemented.
