# Competition Demo Guide

## What this Phase 1 prototype proves

The application implements a complete perception path for a future aerial
grasping platform:

```text
Replaceable camera source
    -> pretrained object detection
    -> pretrained monocular metric depth
    -> foreground-aware RGB-depth fusion
    -> camera-calibrated object distance
    -> live operator visualization
```

It does not claim drone flight, grasp planning, or manipulation. Object
tracking and obstacle advisories are implemented only at the perception layer;
they do not actuate hardware. A reliable and measurable qualification build is
stronger than an unreliable simulation of flight control.

## Preparation

1. Fix the webcam in one position and clean its lens.
2. Use stable, diffuse lighting. Avoid a bright window behind the target.
3. Calibrate at 0.30 m, 1.00 m, and 2.00 m using the README.
4. Place measured floor markers at those distances.
5. Close applications that may use the webcam.
6. Activate Python 3.10 and run `python main.py`.

## Three-minute live demonstration

1. **Architecture - 30 seconds:** Explain that `VideoSource` isolates the
   webcam and can later be replaced by a drone stream without changing the
   perception pipeline.
2. **Detection - 30 seconds:** Present two pretrained COCO objects and show
   class, confidence, box, and center.
3. **Depth - 30 seconds:** Point out that the depth map preserves object
   boundaries and orders near and far surfaces.
4. **Fusion and tracking - 45 seconds:** Move an object between measured
   markers and show its calibrated distance and persistent ID. Use a sparse
   chair to demonstrate that its segmentation mask rejects background.
5. **Safety - 30 seconds:** Select a bottle as the grasp target, then place a
   person or chair in the marked flight corridor. Show the risk level and
   `HOLD / CLIMB` or steering advisory.
6. **Engineering - 30 seconds:** Show automatic CPU/CUDA selection, adaptive
   inference scheduling, depth confidence, calibrated `X/Y/Z`, CSV telemetry,
   and `validation_report.json`.
7. **Road map - 15 seconds:** State that the advisory interface will later
   connect to PX4/ROS 2; do not claim that flight control is implemented.

## Claims to make carefully

- Say **estimated and camera-calibrated monocular distance**, not sensor-grade
  ground truth.
- Report the measured calibration error observed at the floor markers.
- Explain that monocular metric depth is useful when payload, cost, or power
  prevents using a hardware depth sensor.
- State that pretrained models are used and no training was performed.
- Call steering output a **perception advisory**, never an autonomous command.
- Show the held-out MAE/RMSE report instead of describing accuracy vaguely.

## Recovery commands

Fast CPU profile:

```powershell
python main.py --yolo-size 320 --depth-size 140 --detect-every 3 --depth-every 8
```

Repeatable headless performance check:

```powershell
python main.py --profile fast --headless --max-frames 100
```

Qualification demo with target and telemetry:

```powershell
python main.py --target-class bottle --telemetry runs\qualification_demo.csv
```

Full evidence recording:

```powershell
python main.py --profile balanced --target-class bottle --telemetry runs\demo.csv --record-session runs\demo_session
```

During the demo, left-click the target, move it slowly toward the camera to
show velocity/TTC, place a second object in the corridor to force
`HOLD / REPLAN`, and point out the grasp marker, orientation axis, occupancy
inset, image-quality status, and mission state. Keep uncertainty mode disabled
for the smooth live presentation; show it separately as an accuracy feature.

Reset and recalibrate:

```powershell
python main.py --reset-calibration --calibrate-distance 0.30 --calibration-class person
```
