# Presentation Content — Dynamic Aerial Grasping

## Recommended deck length

Use 12–14 slides for a 7–10 minute presentation. Keep each slide visual and
limit the main slide to 3–5 points. Use the speaker wording below for details.

---

## Slide 1 — Title

### On-slide wording

**Dynamic Aerial Grasping**

**Low-Cost RGB-D Perception for Unstructured Environments**

Phase 1: Monocular Vision, Tracking, Risk Awareness, and Grasp Readiness

Team name • Department • Institution

### Opening wording

> Drones are excellent at observing an environment, but they rarely understand
> whether an object is reachable, dangerous, or suitable for physical
> interaction. Our project develops the perception foundation required to
> transform a camera-equipped UAV from a passive observer into a future aerial
> manipulation platform.

---

## Slide 2 — Problem Statement

### On-slide wording

**Current drones can see—but cannot reliably understand and interact.**

- A 2D camera does not directly provide object distance.
- Unstructured scenes contain unknown objects, people, and obstacles.
- Aerial grasping requires detection, depth, tracking, risk awareness, and
  grasp-point reasoning in real time.
- LiDAR, stereo cameras, motion capture, and specialized manipulators increase
  cost, payload, power consumption, and integration complexity.

### Speaker wording

> Before a drone can grasp an object, it must answer five questions: What is the
> object? Where is it? How far away is it? Is the approach safe? Where could it
> be grasped? Phase 1 addresses these questions using only a normal RGB camera
> and pretrained artificial-intelligence models.

---

## Slide 3 — Proposed Solution

### On-slide wording

**A modular monocular RGB-D perception stack**

- Detect and segment objects using **YOLO11-Seg**.
- estimate scene depth using **Depth Anything V2 Metric**.
- Fuse object masks with depth for foreground-aware distance.
- Track objects and estimate motion, 3D position, and time-to-collision.
- Analyze approach risk and candidate grasp points.
- Present results through a real-time operator dashboard.

**Current input:** laptop webcam  
**Future input:** UAV camera stream  
**Architecture impact:** only the video-source implementation changes.

### Speaker wording

> We designed the camera as an interchangeable source. The perception,
> tracking, fusion, risk, and visualization modules do not depend on the laptop
> webcam. A future drone stream can therefore replace it without rewriting the
> pipeline.

---

## Slide 4 — System Workflow

Use `presentation_assets/rgbd_workflow.png` as a full-slide image.

### One-line narration

> Every frame moves from RGB acquisition to semantic detection, metric-depth
> inference, foreground-aware fusion, temporal understanding, safety and grasp
> analysis, and finally an operator-facing decision dashboard.

---

## Slide 5 — Why YOLO11-Seg?

### On-slide wording

**YOLO11-Seg: object identity and precise foreground regions**

- Pretrained instance segmentation—no training performed.
- Produces class, confidence, bounding box, center, and object mask.
- Lightweight nano model supports CPU demonstration.
- Integrated ByteTrack assigns persistent IDs across frames.
- Segmentation masks reject background pixels inside loose bounding boxes.

### Important wording

> We use segmentation rather than only bounding boxes because a box around a
> person, chair, or bottle often contains large areas of background. Fusing all
> box pixels with depth would bias the estimated object distance.

Do not say “YOLO calculates distance.” YOLO supplies semantic detections and
masks; the depth network and fusion module estimate distance.

---

## Slide 6 — Why Depth Anything V2?

### On-slide wording

**Depth Anything V2: depth from a single RGB frame**

- Pretrained **Small Metric Indoor / Hypersim** checkpoint.
- Produces a dense depth estimate for every image pixel.
- Runs automatically on CUDA when available and falls back to CPU.
- Optional flip-consistency mode estimates depth uncertainty.
- Camera-specific calibration corrects systematic scale and offset.

### Important wording

> A monocular model estimates depth from learned visual cues such as
> perspective, scale, texture, and occlusion. It does not physically measure
> range like LiDAR. We therefore describe the output as a
> **camera-calibrated monocular metric estimate**, not sensor-grade ground
> truth.

Do not say “the webcam became a true depth sensor.” Say “the system synthesizes
an estimated RGB-D representation.”

---

## Slide 7 — RGB-D Fusion and Distance Estimation

### On-slide wording

**Foreground-aware metric fusion**

1. Resize the segmentation mask to the depth-map resolution.
2. Erode uncertain mask boundaries.
3. Remove invalid and non-finite depth values.
4. Select the foreground depth layer.
5. Use robust median depth instead of a single center pixel.
6. Apply persistent camera calibration.
7. Temporally filter the measurement.

**Output:** object class • confidence • mask • track ID • distance • depth
confidence

### Speaker wording

> The system does not sample one pixel at the center of a box. It combines the
> segmented foreground region with robust statistics and temporal filtering.
> This directly addresses background leakage and unstable frame-to-frame
> readings.

---

## Slide 8 — Tracking, Localization, and Safety

### On-slide wording

**From perception to situational awareness**

- Persistent IDs using ByteTrack
- Approximate camera-relative coordinates: **X, Y, Z**
- Relative approach velocity
- Time-to-collision estimate
- Protected classes such as people
- Central flight-corridor risk assessment
- Advisories: **CLEAR • CAUTION • HOLD / REPLAN**
- Local X/Z occupancy visualization

### Safety statement

> The current system generates perception advisories only. It does not send
> flight commands or claim certified collision avoidance.

---

## Slide 9 — Grasp Readiness

### On-slide wording

**Perception-level grasp analysis**

- Operator or class-based target selection
- Safe interior grasp point from the segmentation mask
- Object orientation estimated from mask geometry
- Camera-relative 3D grasp-point estimate
- Graspability score based on mask quality and geometric stability
- Mission states from search to **GRASP POINT READY**

### Speaker wording

> This is not manipulator control or complete 6-DoF grasp planning. It is a
> perception-level candidate that tells the future control stack which object
> is selected and where a stable image-based grasp point may exist.

---

## Slide 10 — Engineering and Optimization

### On-slide wording

**Designed for demonstration on current hardware**

- Python 3.10 modular architecture
- Automatic CPU/CUDA device selection
- Fast, balanced, and accurate profiles
- Scheduled detector and depth inference
- Cached predictions between neural-network updates
- OpenVINO-optimized YOLO segmentation on CPU
- Optional uncertainty mode
- CSV telemetry, synchronized recording, and offline replay
- Replaceable `VideoSource` abstraction

### Verified current-laptop results

- **11/11 automated regression tests passed**
- Webcam, model loading, segmentation, tracking, fusion, and dashboard
  validation passed
- **9.78 FPS** measured over a 200-frame fast-profile headless run
- Python dependency integrity check passed

Do not claim a universal FPS. Say this is the measured value on the current
laptop and that lighting, object count, model profile, and hardware affect it.

---

## Slide 11 — Competitive Landscape

Use `presentation_assets/competitive_landscape.png` as a full-slide image.

### Speaker wording

> These are adjacent alternatives, not identical products. DJI Enterprise and
> Flyability emphasize mapping and inspection, while Skydio emphasizes
> autonomous navigation. Research aerial manipulators demonstrate real
> grasping, but generally require custom aircraft, manipulators, RGB-D or
> motion-capture systems, and sophisticated control. Our present contribution
> is an accessible monocular perception bridge that can later be integrated
> with a physical UAV and gripper.

### Positioning statement

**Our differentiation is not better raw ranging than LiDAR. It is achieving a
broad perception prototype using one low-cost RGB camera, pretrained models,
and a hardware-independent architecture.**

---

## Slide 12 — Validation Plan and Evidence

### On-slide wording

**Validation must be measurable**

- Place targets at measured 0.30 m, 1.00 m, and 2.00 m reference positions.
- Calibrate using multiple distances.
- Evaluate unseen reference distances.
- Report MAE, RMSE, median error, and percentage error.
- Demonstrate near/far ordering and temporal stability.
- Show segmentation-mask fusion on sparse objects.
- Show track-ID persistence during object motion.
- Introduce an obstacle and verify corridor-risk escalation.
- Record the dashboard and telemetry for repeatable evidence.

### Honest success criteria

- Correct object detection and foreground segmentation
- Stable tracking identity
- Correct near-to-far ordering
- Calibrated estimates within a reported experimental error range
- Risk state changes consistently with object position
- Real-time performance on the target laptop

Never invent an accuracy percentage. Insert measured results only after the
held-out validation experiment.

---

## Slide 13 — Limitations and Risk Mitigation

### On-slide wording

| Current limitation | Mitigation |
|---|---|
| Monocular scale ambiguity | Multi-point calibration and uncertainty |
| Domain shift and unusual objects | Confidence filtering and future dataset evaluation |
| Motion blur / poor lighting | Image-quality monitoring and conservative enhancement |
| No true free-space reconstruction | Estimated occupancy now; stereo/LiDAR later |
| No physical UAV or gripper | Modular source and control interfaces prepared |
| No certified avoidance | Advisory-only output and protected-person rules |

### Speaker wording

> A strong prototype should expose uncertainty rather than hide it. Our
> dashboard separates estimated depth, confidence, calibration status, and risk
> state so that failure conditions are visible during evaluation.

---

## Slide 14 — Roadmap

### On-slide wording

**Phase 1 — Implemented**

Detection • segmentation • metric-depth estimation • RGB-D fusion • tracking •
3D localization • risk advisories • grasp readiness • validation tooling

**Phase 2 — Perception and planning**

Stronger multi-object tracking • optical flow • SLAM • dynamic obstacle
prediction • grasp-pose estimation • trajectory simulation

**Phase 3 — UAV integration**

PX4 • MAVLink • ROS 2 • onboard compute • live telemetry • hardware safety
interlocks

**Phase 4 — Physical manipulation**

6-DoF pose • manipulator control • visual servoing • force-aware grasping •
closed-loop trajectory planning

---

## Final Slide — Closing

### On-slide wording

**From “seeing objects” to “understanding interaction opportunities.”**

One camera • pretrained AI • modular perception • measurable validation

### Closing pitch

> We are not presenting a finished autonomous grasping drone. We are presenting
> a validated perception foundation that already detects, segments, estimates
> depth, tracks motion, evaluates risk, and proposes grasp-ready targets using
> today’s laptop hardware. With a month of hardware development, the same
> modular pipeline becomes the visual intelligence layer for a PX4- or
> ROS 2-based aerial manipulator.

---

## Suggested 30-second elevator pitch

> Dynamic aerial grasping requires much more than object detection. A drone
> must understand object identity, distance, motion, approach risk, and possible
> grasp locations. Our Phase 1 prototype uses YOLO11 segmentation and Depth
> Anything V2 to create an estimated RGB-D perception system from one ordinary
> webcam. It combines mask-aware distance fusion, persistent tracking,
> camera-relative localization, time-to-collision, obstacle advisories, and
> grasp-readiness analysis in a modular real-time dashboard. The current system
> is validated on laptop hardware, and its replaceable video-source architecture
> is designed for later PX4 and ROS 2 drone integration.

## Likely judge questions

### “How can one camera produce metres?”

> The pretrained metric-depth model supplies a metric prior, and we correct its
> systematic camera-domain error using multi-point calibration. The result is an
> estimated, calibrated monocular distance—not direct physical ranging.

### “Why not use LiDAR or a RealSense camera?”

> Those sensors provide stronger geometry and are planned upgrades. The Phase 1
> research question is how far a low-cost single-camera platform can progress
> using pretrained perception, while preserving a modular path to better
> sensors.

### “Is this actually aerial grasping?”

> It is the implemented perception and grasp-readiness layer for aerial
> grasping. Physical flight, 6-DoF grasp planning, and manipulator control are
> future hardware phases and are clearly separated in the architecture.

### “What is novel?”

> The individual pretrained networks are not claimed as novel. The contribution
> is their modular integration into a foreground-aware, calibrated, temporally
> stable perception pipeline that adds tracking, risk, uncertainty, occupancy,
> grasp readiness, evidence recording, and a clear migration path from a laptop
> webcam to a UAV.

### “What happens when the model is wrong?”

> Low-confidence detection, poor image quality, high depth disagreement, or an
> unsafe obstacle state lowers trust and can force a HOLD / REPLAN advisory. The
> prototype exposes uncertainty rather than issuing autonomous control.

## Visual design guidance

- Use a dark navy background with cyan, white, green, and limited orange.
- Use one main message per slide.
- Use screenshots for implementation evidence, not decorative stock photos.
- Put “IMPLEMENTED” and “FUTURE” labels on roadmap elements.
- Keep body text at least 24 pt and titles at least 32 pt.
- Avoid calling the system “fully autonomous.”
- Avoid claiming LiDAR-level accuracy.
- Avoid placing full source code in the presentation.
