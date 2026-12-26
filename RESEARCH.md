# Can third-person video teach a Unitree G1 to move?

Feasibility review for vid2mov · 26 December 2026

**Recommendation — build a simulation pilot.** Start with short clips of one person walking, stopping, turning, sidestepping and gesturing on level ground. Use a pretrained controller to test the resulting motions. Spend money on training only when the video supplies something missing from existing motion libraries and a controlled experiment can measure the benefit.

The strongest use case is a behavior you can **see repeatedly but cannot easily capture in a motion studio**. For ordinary walking, first see what a released controller and existing motion library already do. For a new manner of stepping around a tight corner, the timing, weight shifts and foot placements in video could be valuable. For carrying a heavy box, two almost identical videos can imply very different loads, grip forces and balance corrections.

This is a review of primary papers, model cards and code documentation. No end-to-end run or hardware test was performed. Reported numbers are the authors' results. The trial sizes and decision thresholds below are proposed engineering choices.

## What training data would we actually get?

| Product | How to produce it | What it can teach |
|---|---|---|
| Human motion | Estimate how the body moves in the world, with timing, estimated contacts and uncertainty | A motion prior, style, step timing and a reusable source for other robots |
| Robot reference | Fit the movement to a particular skeleton, limits, feet and workspace | A desired trajectory for motion tracking, planning or reinforcement learning |
| Robot experience | Run a feedback controller in physics and log what it sensed, commanded and achieved | Imitation of that controller, recovery behavior and evaluation of feasibility |
| Task demonstrations | Add the environment, task goal, object state, sensor observations and success labels | Decisions such as when to turn, which foot to put on a step or how to approach a door |

For example, a video shows a left turn. A reference says where the pelvis and feet should go. When the simulated floor is slippery the controller may take a corrective step. **That correction is new robot training data.** The video did not reveal the motor commands. Nor does copying a turn teach the robot when a doorway calls for one.

[MoCapAct](https://arxiv.org/abs/2208.07363) provides an early example of this distinction. It released simulated expert observations and actions along with controllers for a virtual humanoid. Its actions belong to that simulator and body. We would generate fresh rollouts for the G1.

## What has actually worked?

### Video to real G1

**The closest precedent is [VideoMimic, CoRL 2025](https://proceedings.mlr.press/v305/allshire25a.html).** The team used 123 smartphone clips, reconstructed the person and surroundings, trained motion trackers, and distilled behavior into one controller. A physical 23-DoF G1 climbed and descended stairs and sat down and stood up from furniture. At deployment an operator supplied joystick commands and the robot used onboard body sensing and a LiDAR height map. Removing motion-capture pretraining hindered learning. The authors also report camera drift, poor reconstructions of low-texture surfaces and occasionally jerky recoveries. These are hardware demonstrations without a general success rate for arbitrary videos. [Experiments and limitations, §§5–7](https://arxiv.org/html/2505.03729v1) · [Released pipeline](https://github.com/hongsukchoi/VideoMimic)

**[HDMI](https://arxiv.org/html/2509.16757v3) shows what interaction adds.** The G1 completed 67 continuous door runs before failure. The team extracted object trajectories, simulated interaction, and used external motion-capture markers on the robot and objects during deployment. The suitcase reference came from an existing dataset. For a door-opening project, budget for door geometry, hinges, contact and state estimation. Copying the person's arm path covers only part of that problem.

### How often does a reconstructed motion work?

The [ViT-H preprint, Table 2 and Appendix C](https://arxiv.org/html/2610.32966v1) compares methods with a common G1 tracker in MuJoCo. Its held-out video-only set contained 282 clips totaling 39.1 minutes. The paper also evaluated two datasets with measured human motion. Values below are **simulation tracking success**, assessed against each method's own generated reference.

| Reference generator | EMDB | RICH | Video-only |
|---|---:|---:|---:|
| Measured human motion → adapted GMR | 91.0% | 100.0% | unavailable |
| GVHMR → adapted GMR | 61.7% | 90.3% | 50.3% |
| GEM → adapted GMR | 73.0% | 90.3% | 51.7% |
| ViT-H offline before tracker feedback | 89.5% | 100.0% | 74.8% |
| ViT-H offline after tracker feedback | 90.2% | 100.0% | 80.0% |

Three takeaways matter for vid2mov.

1. Even the same modular method varied considerably across datasets. A demo selected from one clean scene tells us little about the yield from an external video collection. GMR here included retries and filtering. The GEM row does not benchmark the GEM-X/SOMA stack proposed below.
2. On video-only clips, feedback improved the direct model by **5.2 percentage points**. The full 29.7-point gap to GVHMR plus GMR includes differences in model and training. The authors also demonstrate real G1 motion, but the percentages above come from simulation.
3. Success alone can reward an overly cautious robot that barely moves. The [released tracker](https://github.com/mileret/ViT-H-release/blob/main/g1_tracker/README.md) checks pelvis height, orientation and ankle/wrist height errors. It cannot establish that the robot turned the correct amount relative to the person. Score source fidelity separately.

### Does adding video improve a policy?

The evidence supports a **hybrid dataset**. [HoloMotion-1, §5](https://arxiv.org/html/2605.15336v2) reports training with over 2,000 hours of video-derived motion plus cleaner studio and in-house recordings. [SONIC](https://arxiv.org/abs/2511.07820) shows how much a strong baseline can already do using 700 hours of motion capture. Different models, compute budgets and test sets prevent a causal comparison. ViT-H's feedback experiment improves a reference generator. It does not measure the benefit of adding your videos to a low-level controller.

Data quality can matter even with clean capture. [Retargeting Matters, Tables I–II](https://arxiv.org/html/2510.02252v1) found that policies could stay upright while tracking poorly. In a [December 2026 preprint](https://arxiv.org/html/2612.09601v1), incorporating robot friction and self-collisions in retargeting reduced the fraction of penetrating frames from 26.9% to 0.5% versus an idealized model. Under perturbations on another simulator model, survival improved from 165/180 to 178/180 runs. The authors demonstrated seven selected motion-capture segments on hardware. This supports testing physical feasibility early, with no implied success rate for video.

## What I would build

### 1. Start at the simulator and work backwards

Use the **29-actuated-joint G1 body without fingers** as the first simulation target. This matches the [ProtoMotions G1 tracker](https://github.com/NVlabs/ProtoMotions/blob/main/data/pretrained_models/motion_tracker/g1-bones-deploy/MODEL_CARD.md). Verify the exact physical configuration before investing in a hardware path. [Unitree's specifications](https://www.unitree.com/g1/) list 23 degrees of freedom on the standard G1 and a configurable EDU line. [Unitree directs programming and SDK customers to EDU](https://shop.unitree.com/products/unitree-g1). A 29-output policy cannot be assumed to work on a 23-joint unit by deleting channels.

Run the provided walk and wave through [ProtoMotions' standalone MuJoCo test](https://github.com/NVlabs/ProtoMotions/blob/main/docs/source/tutorials/workflows/g1_deployment.rst). The ONNX tracker outputs joint targets based on proprioception, action history and future reference frames. The simulator must integrate the floating body under gravity, contacts and bounded actuators. Use direct pose playback only to inspect geometry. Save synchronized views of the source, fitted reference and freely simulated robot.

The documented test runs on CPU. On this Apple Silicon Mac, start headless. MuJoCo's passive viewer on macOS uses [mjpython](https://mujoco.readthedocs.io/en/stable/python.html). Check package compatibility before relying on the whole stack locally. Use a Linux NVIDIA machine for heavier vision inference and GPU training. No cluster or physical robot is needed for the first motion test.

### 2. Compare two ways to turn a video into a reference

| Route | Why use it | Main work or dependency |
|---|---|---|
| **Portable default** — [GEM-X Body Motion](https://github.com/NVlabs/GEM-X) → [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter) → ProtoMotions | Retain world motion, correct contacts, then fit the same source to G1 and another robot | Verify SOMA export, bone conventions, ground alignment and CSV conversion |
| **G1 benchmark** — [ViT-H offline](https://github.com/mileret/ViT-H-release) → G1 reference → MuJoCo | Directly predicts a motion the G1 can track. Useful early comparison and possible shortcut | Linux/CUDA, separate SAM 3D Body and MHR assets, checkpoint access and G1-specific outputs |
| **Independent diagnostic** — [GVHMR](https://github.com/zju3dv/GVHMR) → [GMR](https://github.com/YanjieZe/GMR) | GMR supplies a direct GVHMR import and supports many target bodies. Useful for testing where the default route fails | Check project registration and body-model licenses first |

ViT-H's repository documents offline weights and a separate tracking policy. I could verify its documentation but could not confirm direct access to its checkpoint host. Keep this comparison optional. If comparing generators, run **the same tracker** on both after conversion. If each uses its own tracker, label the result a comparison of complete systems.

Start with a fixed camera, one continuously visible person, both shoes in frame, a flat floor and a known length in the scene. Capture a neutral start and finish. For external footage, split on cuts, reject speed changes and identity switches, preserve timestamps and tag uncertain scale. Group repeated uploads and different angles of the same performance before splitting the data.

Use temporal `motion-video` with static camera mode for known tripod footage. Store both raw and contact-corrected estimates. For moving cameras, estimate camera motion and validate the trajectory against visible floor features. [GEM-X's inference notes](https://github.com/NVlabs/GEM-X/blob/main/docs/DEMO.md) explain that the released model uses camera rotation but does not tie its world trajectory to the scene through estimated camera translation and depth. A plausible skeleton can slide across the floor. For stairs or furniture, model the actual surfaces and retain their metric dimensions.

### 3. Keep the portable part explicit

Save four linked records per clip, each versioned independently.

| Record | Minimum useful fields |
|---|---|
| Source | Clip ID, source and reuse rights, person/session group, time range, camera assumptions, scale evidence, train/test split |
| Human | Timestamps, named skeleton and rest pose, local rotations, world pelvis trajectory, landmarks, contact intervals, confidence, ground plane and scene anchors |
| Robot reference | Robot model hash, named joints, base pose, joint positions and velocities, expected contacts, retiming, conversion versions and rejection reasons |
| Rollout | Policy and simulator versions, seed and perturbations, observation history, goal/reference window, raw action, applied joint target, measured state, simulated actuator forces, contacts, failure time and metrics |

Use metres, radians, seconds, a right-handed Z-up world and explicitly ordered quaternions internally. Keep the mapping to original video time. The [SOMA converter](https://github.com/NVIDIA/soma-retargeter) expects a specific base skeleton in BVH. GEM-X produces a prediction file. Validate an adapter with a neutral pose, one left step and a right turn before processing batches. The [ProtoMotions SEED importer](https://github.com/NVlabs/ProtoMotions/blob/main/docs/source/getting_started/seed_g1_csv_preparation.rst) expects centimetres, degrees and extrinsic XYZ root angles. [ViT-H tracking](https://github.com/mileret/ViT-H-release/blob/main/g1_tracker/README.md) expects metres, radians, wxyz and Isaac Lab joint order. Verify a round trip with forward kinematics. Never infer joint order from column count.

Retarget a subset to **Booster T1 or Unitree H2** using the same human records. Preserve step sequence, hand targets, heading changes and contact timing while allowing different stride length, joint angles and timing. Repeat feasibility tests with each robot's collision geometry, actuators and controller. [MimicAll](https://arxiv.org/abs/2610.33508) reports encouraging shared-policy simulation results with explicit body descriptors and matched references. A reusable human dataset is a realistic first goal. A universal hardware controller remains a separate research project.

### 4. Make the rollout useful for learning

Log the observation **before** the action and the resulting state after the simulation step. Separate intended angles, controller outputs, clipped commands and simulated torques. Expose only signals available at deployment to a student policy. Exact simulator contacts can be training labels. If the teacher looks ahead in the reference, provide that same window or train a causal student with its own evaluation.

For a motion-conditioned policy, train on accepted references with tracking rewards, or distill successful controller rollouts. For a command-conditioned policy, add explicit commands and vary starting poses, speeds and destinations. For a visual policy, render synchronized views from the robot's sensor locations and validate on real observations. External video alone does not supply the robot's onboard view. Keep failures for diagnosis and recovery experiments, separately labeled from successful demonstrations.

## The pilot that would change the decision

### Test A — Can we reliably recover and execute the movement?

1. **Verify the controller.** Use the supplied G1 examples and a small set of permitted clean references matched to the target behaviors. If the tracker struggles with clean motion, fix model alignment, initialization and controller setup before changing the vision model.
2. **Record 30 paired trials.** Have three people each perform five movements twice, once slowly and once naturally. Use walking to a stop, a 90° turn, two lateral steps, a shallow squat and a standing reach. Record 5–10 seconds per take. Film each take from two synchronized positions if possible. Process just one view and reserve the other to check depth, step events and hand placement. Use floor marks for distance and heading. This tests monocular inference even when two cameras are available for evaluation.
3. **Add 20 external clips** covering those movements, selected before processing. Include handheld and partially occluded examples. Report separately how many are unusable, how many pass automatically and how many require edits. For a paired scientific check, [EMDB](https://eth-ait.github.io/emdb/) supplies video and measured motion. Run the same retargeter and tracker on measured and estimated poses. The gap helps isolate perception loss.
4. **Evaluate from a standing start.** Report separately any runs initialized directly into the reference pose and velocity. Test the transitions into and out of the skill. Run one nominal simulation and ten repeatable perturbation trials per candidate, varying initial state, latency, observation noise, joint gains and floor friction over documented plausible ranges. Use identical perturbations for competing methods.

| Question | What to measure |
|---|---|
| Does it match the person? | Correct side, step count, stance timing, heading, displacement relative to leg length and task-specific hand/foot targets. Check the held-out view. A stationary robot fails a walking task. |
| Is the fitted reference plausible? | Foot travel during stance, floating feet, floor and self-penetration, joint and velocity limits, implausible acceleration and manual edits |
| Did it execute? | Completion, time to first failure, global root drift, body-relative tracking error, unintended contacts, fraction of time actuators saturate and stable return to standing |
| Is collection economical? | Unique accepted motion minutes per source hour, GPU time, manual review time and total cost per accepted minute, split by source and skill |

**Proposed go/no-go rule for a second batch.** First require reliable clean controls. Count a clip as usable if the correct behavior survives, it completes nominally and in at least 9/10 perturbed trials, and it passes the declared contact and actuator checks. For a turn, for example, require the right direction and final yaw within 15° of the marked target. For a sidestep require both steps in the correct direction. Fix criteria before evaluating. Try for at least 24/30 controlled and 10/20 external clips without manual motion edits. These small numbers screen for engineering problems. They cannot establish hardware reliability.

Use all input clips in the denominator, including detection failures. Count accepted seconds once, even if you run the clip 100 times. For example, if 60 minutes of video yields 12 unique usable minutes, a €60 processing and review bill works out to €5 per usable minute. Compare with recording the same behaviors deliberately or licensing them. If only controlled footage works, a guided capture tool may still be worthwhile.

### Test B — Does this data improve learning?

Collect an independent evaluation set with new performers, locations and movement variants before training. Keep all takes, crops, mirrored versions and near duplicates of a performance together. The 50-clip screening batch is too small to establish generalization. Scale one promising skill family first.

| Training arm | Purpose |
|---|---|
| A. Existing clean motion only | Establish the best baseline with repeated sampling |
| B. Clean motion plus additional clean references | Measure the benefit of ordinary additional motion at matched duration |
| C. Clean motion plus filtered video references | Measure the incremental value of the new source |
| D. Clean motion plus minimally filtered video, simulation only | Test whether quality screening earns its cost |

Use identical starting checkpoints, robot, action interface, training steps and sampling budget. Match skill mix and added duration across B–D where possible. Use at least three training seeds and evaluate on the same held-out references and perturbations. Keep a separate test for rare movements unique to video. Compare performance per euro as well as per hour of data. Report paired differences by clip, variation across seeds and uncertainty grouped by performer/session. Hundreds of retries on one clip do not constitute hundreds of independent examples.

An example investment criterion is a **10 percentage point gain over A** in held-out completion on the desired movements, with preserved motion fidelity and no more than a two-point loss on common skills. Compare C to B at equal cost before attributing the gain to video. If results are noisy, expand the held-out set. If the frozen controller already solves the problem, ship the reference library and evaluation process first. [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking) and [ProtoMotions](https://github.com/NVlabs/ProtoMotions) are training options when a measured failure warrants it.

## Before scaling or buying hardware

**Rights and provenance.** Prefer footage you own or have explicit permission to process and train on. Record permitted uses of the original, derived motion, trained weights and redistribution separately. Public availability alone is insufficient. Check the versions actually used.

- [GEM-X](https://huggingface.co/nvidia/GEM-X) lists the NVIDIA Open Model License for weights. [SOMA-X](https://huggingface.co/nvidia/SOMA-X) lists Apache 2.0. Verify detectors, robot assets and any optional body models separately.
- [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter#license) separates its sample motion evaluation license from its source license. [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) offers 142,220 annotated motions, but the [dataset agreement](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md) limits eligibility to defined academic users and qualifying startups unless separately licensed. Check terms before downloading. The [ProtoMotions model and code terms](https://github.com/NVlabs/ProtoMotions#license) are separate.
- [GVHMR's current license](https://github.com/zju3dv/GVHMR/blob/main/LICENSE) includes project registration and commercial scope conditions. The [SMPL-X model license](https://smpl-x.is.tue.mpg.de/modellicense.html) restricts use to noncommercial scientific research under its terms. Review all assets even for a repository with permissive code.

**Physical transfer.** Match the exact EDU revision, end effectors, payload, joint ordering, gains, action scaling, IMU frames, control timing and network delay. Validate the exported policy and deployment software against a second robot model or simulator, including loss of commands, watchdog behavior and transitions. Compare telemetry with a known-good controller. Obtain qualified supervision, a clear exclusion zone, appropriate fall protection and an independently tested emergency stop. Begin with supported, low-energy standing motions under the manufacturer's procedures. The [Unitree deployment example](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/README.md) starts hoisted and warns that exiting to damping can cause a fall. The [tracker model card](https://github.com/NVlabs/ProtoMotions/blob/main/data/pretrained_models/motion_tracker/g1-bones-deploy/MODEL_CARD.md) explicitly disclaims safety certification. Never stream raw video fits to the motors.

**Bottom line.** The first deliverable should be a synchronized video of the human, the intended robot motion and the physically simulated result, with a scorecard covering every attempted clip. The business or research case rests on how cheaply the system adds useful, distinctive behaviors that transfer to unseen examples.
