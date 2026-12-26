# vid2mov

Reconstruct a person from a fixed camera, fit a 29-joint Unitree G1 and compare the intended movement with a free-standing robot in MuJoCo. The first controller targets slow gestures and shallow squats with both feet on the floor.

The only learned component is Google's pose landmark detector, used for image coordinates and confidence. The human skeleton fit, foot contacts, inverse kinematics, controller, checks and preview live here. [RESEARCH.md](RESEARCH.md) contains the earlier literature survey and alternative approaches.

## Run the examples

From the project root with uv and Python 3.12, run

```sh
uv sync --locked
uv run python -m vid2mov --demo --out runs/demo
uv run python -m vid2mov --demo squat --out runs/squat
uv run pytest -q
```

Open `comparison.mp4` in either output folder. The examples generate synthetic 2D observations, exercise reconstruction through simulation and need no detector weights. The three panels show the input, the fitted reference and the dynamic simulation. The right panel freezes at a detected fall. The video exporter reads the G1 mesh transforms from MuJoCo’s visual scene and draws the triangles on the CPU. It requires a C++17 compiler (`c++`, available with Xcode Command Line Tools on macOS) and runs without a window server or GPU. Use `--no-preview` to bypass rendering.

## Inspect the G1

Run the first command to inspect the original Unitree model in a neutral pose. The second command loops a saved simulation in MuJoCo’s native viewer. Drag to orbit and scroll to zoom. Close the window to exit. On macOS the command starts `mjpython` from the project environment automatically.

```sh
.venv/bin/python -m vid2mov.view
.venv/bin/python -m vid2mov.view --replay runs/demo/rollout.npz
```

Replay reads saved joint positions and timestamps. It does not run the controller a second time. To compare a fitted pose with the simulation, substitute `reference.npz` for `rollout.npz`. For the adapted lift use `runs/pickup/adapted/pinch.npz` or `open.npz` and keep the adjacent `metrics.json` with the payload mass.

For a headless preview, export three views to PNG or a robot-only replay to MP4. The lighting, grid and shadows are software-rendered. Hidden collision shapes and IMU sites stay out of the picture. The blue spheres in the lift are the simulated grip pads.

```sh
.venv/bin/python -m vid2mov.view --snapshot runs/g1/unitree-g1.png
.venv/bin/python -m vid2mov.view --replay runs/demo/rollout.npz --at 2 --snapshot runs/g1/reach.png
.venv/bin/python -m vid2mov.view --replay runs/demo/rollout.npz --movie runs/g1/demo.mp4
```

## Use a recording

Download the [Google pose landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) asset once before running on real video:

```sh
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o assets/pose_landmarker_full.task
```

Use a steady, level camera and a short, unmirrored clip of one person. Keep the joints visible and begin upright. Give each trial a new output directory. Reusing one replaces its results.

```sh
uv run python -m vid2mov --video "take.mov" --height 1.75 --view front --out runs/take
uv run python -m vid2mov --keypoints runs/take/observations.npz --height 1.75 --view front --out runs/replay
```

- Set `--height` in metres. Use `--view right` or `--view left` when the person faces that direction on screen. Heading is constant throughout the clip.
- The default detector square is centered and 1.15 times the image height. Use `--crop 640 360 800` to specify the center x, center y and side in pixels, keeping the entire body inside the square.
- Use `--scale` for a measured number of pixels per metre at the subject. Otherwise scale is estimated from the subject's limb lengths. Depth along the camera axis is ambiguous. Avoid movement toward the camera.
- Short gaps are interpolated. A gap over 0.45 seconds in any required landmark stops the default fit. Use `--no-preview` for data only. A preview includes the source imagery. Treat the output directory as private.

## Read the records

All arrays use seconds, metres, radians and Newtons where applicable. The world is right-handed with +X forward, +Y toward the subject's left and +Z up. Load NPZ files with `numpy.load(path, allow_pickle=False)`.

| File | Contents |
| --- | --- |
| observations.npz | Source timestamps and 12 named joints in pixels with confidence. Left then right for shoulders, elbows, wrists, hips, knees and ankles. |
| human.npz | Resampled 30 Hz points, fitted xyz_m and two planted-foot flags in left/right order. |
| reference.npz | Root XYZ, root quaternion wxyz and 29 ordered joint angles in qpos. Also provides the fitted landmark targets. |
| rollout.npz | 500 Hz transitions, reference, controller requests, applied torques, measured normal forces and flags. |
| metrics.json | Source settings, duration, fall time, errors, saturation and screening decisions. |

Each rollout row associates pre-step `state`, `observation`, `reference` and `reference_rate` with `action_nm`, `foot_normal_n` and `next_state`. State concatenates 36 positions and 35 velocities. The 64 observation channels are body-frame gravity direction, base angular velocity, 29 joint angles and 29 joint rates. The reference rate contains only the 29 actuated joint rates. Requested torques before clipping are in `requested_nm`. The last row has `end_of_clip` set, including truncated runs. Check `fell` and the clip-level `passed` before sampling trajectories.

```python
import numpy as np

with np.load("runs/demo/rollout.npz", allow_pickle=False) as r:
    if r["passed"].item():
        inputs = np.column_stack((r["observation"], r["reference"][:, 7:], r["reference_rate"]))
        targets = r["action_nm"]
        print(inputs.shape, targets.shape)
```

The controller has access to simulator state including center of mass. A student trained with the smaller observation may need history. Split train and test data by original take before sampling transitions.

## Interpret a pass

The simulation begins at the first fitted pose with zero velocity. Only the 29 motors drive the robot after initialization. The controller uses proportional and derivative feedback, bias compensation and an approximate static load split between the feet. Tracking requires no detected fall, joint RMS error below 0.15 rad, pelvis displacement error below 0.15 m and less than 1% saturated motor samples. For each limb segment, compare the fitted robot direction with the reconstructed human direction. The worst 95th percentile must be under 35 degrees. These are screening heuristics. They cannot verify the true 3D motion, contact safety or transfer to hardware.

The included [Unitree mechanical description](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof.xml) and its [36 visual meshes](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description/meshes) are distributed with the [Unitree license](assets/UNITREE-LICENSE). The head has an open section in the supplied STL. The standalone viewer keeps the factory collision geometry. Motion experiments preserve the same visual meshes and use separate primitive collision shapes, approximate armature and damping, and ground collisions in the body-only run. The separate pickup run adds payload contacts. Self-collisions, independently actuated head and fingers are absent. Walking, jumps and loaded manipulation require different control and validation. This is a simulation experiment. Do not send its torques to hardware.

## Public video examples

Both examples below use 1280 × 720 stock clips under the [Mixkit Free License](https://mixkit.co/license/#videoFree) ([arm raise #49632](https://mixkit.co/free-stock-video/a-young-man-practicing-karate-moves-49632/) and [deadlift #47890](https://mixkit.co/free-stock-video/man-in-sportswear-doing-a-deadlift-at-the-gym-47890/)). All pixel coordinates refer to the original 1280 × 720 resolution.

### Full-body arm raise

![Arm raise comparison preview](docs/arms-preview.png)

```sh
mkdir -p runs
curl -fL https://assets.mixkit.co/videos/49632/49632-720.mp4 -o runs/arms.mp4
uv run python -m vid2mov --video runs/arms.mp4 --start 0.4 --end 2.3 --fixed-feet --out runs/arms
```

This front-view window tracks a full-body arm raise with both feet planted (`passed: true`, joint RMS error 0.009 rad, max pelvis error 0.014 m, 0% motor saturation, worst limb 95th percentile 21.9°).

### Object tracking and adapted pickup

![Open-pad vs pinch-grip box lift simulation](docs/lift-preview.png)

```sh
curl -fL https://assets.mixkit.co/videos/47890/47890-720.mp4 -o runs/lift.mp4
uv run python -m vid2mov --video runs/lift.mp4 --start 0 --end 5.6 --fixed-feet --object-patch 905 600 60 80 --out runs/pickup
uv run python -m vid2mov.lift runs/pickup --mass 0.35 --sweep
```

Run separate windows when a person leaves the frame or changes facing direction. The commands save full-length raw detections in `observations.npz` before fitting the selected window. Reuse that file via `--keypoints` to adjust the times quickly. Raw `landmarks_2d` contains all 33 image landmarks when available. `human.npz` stores the head roll estimate in degrees clockwise in the image, based on the eyes. NaN indicates missing confidence or too little separation. Turning sideways can also change this estimate. A fixed G1 head follows the torso.

`--fixed-feet` is an explicit stance assumption that overrides inferred contact labels. `--copy-arm right` (or `left`) can be used in side views to copy the visible arm onto the hidden side. `--object-patch` selects a textured region on the object by its left edge, top edge, width and height on the first selected frame (here the right-hand weight plate, tracked across 100% of frames with 208 px vertical travel). Pick a visible edge that stays clear of the hands and inspect the green cross throughout the preview. The tracker uses local template matching and writes pixel coordinates and scores to `object.npz`. Large rotations, camera movement and occlusion can invalidate it. A take with a copied arm or object patch is always tagged for review. Body tracking alone cannot verify a grasp.

### Two separate experiments

1. `runs/pickup/comparison.mp4` tests direct body retargeting. Object motion is observed here. The robot has no load during this baseline. A fall stops the rollout.
2. `runs/pickup/adapted/comparison.mp4` compares two new simulated trajectories. The visible wrist sets the reach timing. The vertical movement of the patch drives a normalized lift profile scaled to a 40 cm target. The controller solves a new symmetric crouch with flat feet, a centered mass and two hand targets. The middle trial keeps the hands open (`lifted: false`). The right trial squeezes the object (`final_lift_m: 0.316`, `lifted: true`). No constraint attaches it to the robot, and the simulation has no access to its future state.

The pickup experiment assumes a 22 × 26 × 34 cm movable box on the floor 35.5 cm ahead of the initial foot origin, and 3.5 cm radius friction pads at the wrists. The default mass is 350 g and pad friction is 1.3. The dimensions, material, grip geometry and mass are experimental choices. The video provides timing and the direction of motion. This experiment cannot establish the weight of the original object or the ability of a physical G1 to grasp it.

The adapted results include `metrics.json`, `open.npz` and `pinch.npz`. Each state has 43 position coordinates followed by 41 velocity coordinates. In each block the robot comes first, followed by the free box. The box position is `state[:, 36:39]`. The two contact normals in `pad_normal_n` are ordered left, right. The lift check requires a rise greater than 10 cm throughout the last 350 ms, contact from both pads for more than 95% of that time and maximum pelvis error below 12 cm. A transient rise followed by a drop fails. The optional `sensitivity.csv` compares the same pinch reference at four masses and three friction settings. Each row represents one deterministic scenario. Estimating success probabilities would require repeated randomized trials.
