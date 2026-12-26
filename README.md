# vid2mov

Monocular human video to a 29-DOF Unitree G1 in MuJoCo. Extracts 2D pose landmarks with MediaPipe, lifts them to a 3D skeleton, solves constrained IK for the G1, and runs a torque-controlled physics rollout.

![Arm raise comparison](docs/arms-preview.png)

## Quick start

Requires Python 3.12, `uv`, and a C++17 compiler (`c++`) for the CPU preview renderer (or pass `--no-preview`).

```sh
uv sync --locked
uv run python -m vid2mov --demo --out runs/demo
uv run python -m vid2mov --demo squat --out runs/squat
uv run pytest -q
```

Each run writes `comparison.mp4` (source / kinematic fit / MuJoCo simulation) plus `.npz` trajectories and `metrics.json`.

## Run on video

Download the [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) model once:

```sh
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o assets/pose_landmarker_full.task
```

Example using a 720p stock clip ([Mixkit #49632](https://mixkit.co/free-stock-video/a-young-man-practicing-karate-moves-49632/)):

```sh
mkdir -p runs
curl -fL https://assets.mixkit.co/videos/49632/49632-720.mp4 -o runs/arms.mp4
uv run python -m vid2mov --video runs/arms.mp4 --start 0.4 --end 2.3 --fixed-feet --out runs/arms
```

Useful flags:
- `--height 1.75` — subject height in metres; `--scale` overrides pixel-to-metre estimation.
- `--view front|left|right` — subject facing direction in the frame.
- `--start` / `--end` — fit a time window in seconds (reuse saved detections with `--keypoints runs/arms/observations.npz`).
- `--crop CX CY SIDE` — fixed square detector crop in source pixels.
- `--fixed-feet` — assume both feet stay planted; `--copy-arm left|right` mirrors the visible arm in side views.

## Box pickup experiment

Track an object patch (`X Y W H` on the first selected frame) and feed its vertical motion into a two-pad MuJoCo lift comparing an open-pad control against a pinch grip on a 350 g box. Example using [Mixkit #47890](https://mixkit.co/free-stock-video/man-in-sportswear-doing-a-deadlift-at-the-gym-47890/):

```sh
curl -fL https://assets.mixkit.co/videos/47890/47890-720.mp4 -o runs/lift.mp4
uv run python -m vid2mov --video runs/lift.mp4 --start 0 --end 5.6 --fixed-feet --object-patch 905 600 60 80 --out runs/pickup
uv run python -m vid2mov.lift runs/pickup --mass 0.35 --sweep
```

![Open pads vs pinch grip box lift](docs/lift-preview.png)

`--sweep` replays the pinch trajectory across four payload masses and three friction coefficients in `runs/pickup/adapted/sensitivity.csv`.

## Viewer

Inspect the G1 model or replay saved `.npz` files in MuJoCo's viewer (uses `mjpython` automatically on macOS) or export headless renders:

```sh
.venv/bin/python -m vid2mov.view
.venv/bin/python -m vid2mov.view --replay runs/demo/rollout.npz
.venv/bin/python -m vid2mov.view --replay runs/demo/rollout.npz --at 2 --snapshot runs/g1/reach.png
.venv/bin/python -m vid2mov.view --replay runs/demo/rollout.npz --movie runs/g1/demo.mp4
```

## Outputs

SI units, right-handed world (+X forward, +Y left, +Z up). Load `.npz` files with `numpy.load(path, allow_pickle=False)`.

| File | Contents |
| --- | --- |
| `observations.npz` | Raw timestamps, 12 named 2D joints in pixels + confidence, and 33 MediaPipe landmarks. |
| `human.npz` | 30 Hz resampled keypoints, lifted `xyz_m`, planted-foot flags, and head roll. |
| `reference.npz` | Fitted 29-DOF G1 `qpos` (root pose + joint angles) and landmark targets. |
| `rollout.npz` | 500 Hz `state`, 64-ch `observation`, `reference`, `action_nm`, `foot_normal_n`, `next_state`, `passed`. |
| `metrics.json` | Run settings, fall time, tracking errors, motor saturation, and pass/fail checks. |

## Notes

- Targets slow gestures and shallow squats with both feet planted; simulation only (do not send torques to hardware).
- Earlier literature notes are in [RESEARCH.md](RESEARCH.md).
- Unitree G1 MJCF and STL meshes are redistributed under the [Unitree license](assets/UNITREE-LICENSE).
