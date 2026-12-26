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

Open `comparison.mp4` in either output folder. The examples generate synthetic 2D observations, exercise reconstruction through simulation and need no detector weights. The three panels show the input, the fitted reference and the dynamic simulation. The right panel freezes at a detected fall. All previews use software drawing of the simulated body poses, so a window server and GPU are unnecessary.

## Use a recording

This workspace already has the detector. On a fresh checkout, download the [Google pose landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) asset once.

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

The included [Unitree mechanical description](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof.xml) comes with its [license](assets/UNITREE-LICENSE). The loader substitutes primitive geometry for mesh files, uses approximate armature and damping, and enables ground collisions only. Self-collisions, independently actuated head and fingers are absent. Walking, jumps and loaded manipulation require different control and validation. This is a simulation experiment. Do not send its torques to hardware.
