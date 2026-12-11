# Panda Data Collection with an OBSBOT PTZ Camera

`panda_data_collect_ptz.py` is a variant of `panda_data_collect_mini.py` that uses an **OBSBOT Tiny 2 Lite PTZ camera instead of the RealSense**. The camera's **pan, tilt and zoom** are teleoperated from the keyboard and recorded as **3 extra action dimensions and 3 extra state dimensions**, so a policy can learn to move the camera as well as the arm.

Everything else (SpaceMouse teleop, GelSight Mini / DM-Tac, success/failure labels, the key bindings) works as in the mini collector.

---

## Contents

1. [Overview](#1-overview)
2. [Files](#2-files)
3. [One-time setup](#3-one-time-setup)
4. [Running a collection session](#4-running-a-collection-session)
5. [Controls](#5-controls)
6. [Command-line options](#6-command-line-options)
7. [Saved data](#7-saved-data)
8. [Action and state definitions](#8-action-and-state-definitions)
9. [Timing and synchronisation](#9-timing-and-synchronisation)
10. [The PTZ server and its ZMQ protocol](#10-the-ptz-server-and-its-zmq-protocol)
11. [Using the env from your own code](#11-using-the-env-from-your-own-code)
    - [11b. Inference (policy rollout)](#11b-inference-policy-rollout)
    - [11c. Training (Diffusion Policy)](#11c-training-diffusion-policy)
12. [Troubleshooting](#12-troubleshooting)
13. [Known limitations](#13-known-limitations)

---

## 1. Overview

```
 ┌──────────────── Docker (Ubuntu 24.04) ───────────────┐
 │ pyobsbot/ptz_server.py                               │
 │   OBSBOT SDK (libdev) ── USB ──► gimbal + zoom       │
 │   PULL  tcp://*:5570  ◄── targets {pan,tilt,zoom}    │
 │   PUB   tcp://*:5571  ──► measured state @ 10 Hz     │
 └──────────────────────────────────────────────────────┘
                 ▲ commands            │ state
                 │                     ▼
 ┌──────────── Host, conda env "deoxys" ────────────────┐
 │ panda_data_collect_ptz.py  (10 Hz loop)              │
 │   SpaceMouse ─► robot action (7)  ─┐                 │
 │   keyboard   ─► PTZ target  (3)  ──┴► action (10)    │
 │   RealEnvPTZ                                         │
 │     PTZCamera: /dev/videoN MJPEG 1920x1080@30 (V4L2) │
 │       ├─► camera_0 640x360 RGB  ─► replay_buffer.zarr│
 │       └─► ffmpeg H.264 1080p    ─► videos/<ep>/0.mp4 │
 │     PTZClient ─► ptz_state (3)  ─► replay_buffer.zarr│
 │     LowLevelPanda ─► Franka (action[:7])             │
 └──────────────────────────────────────────────────────┘
```

**Why there are two processes:** the OBSBOT SDK (`libdev.so`) needs glibc ≥ 2.34. This PC runs Ubuntu 20.04 (glibc 2.31), so the SDK only runs inside Docker. The collector talks to it over ZMQ, the same way DM-Tac data arrives. The **video** doesn't need the SDK: it's a normal UVC webcam stream, read on the host with OpenCV.

---

## 2. Files

| File | Role |
|---|---|
| `panda_data_collect_ptz.py` | The collection script (run this) |
| `panda_inference_dp_ptz.py` | Diffusion Policy rollout with the PTZ camera (section 11b) |
| `third_party/diffusion_policy/.../config/train_diffusion_unet_real_ptz_workspace.yaml`, `config/task/real_ptz_image.yaml`, `dataset/real_ptz_image_dataset.py` | Training config, task and dataset (section 11c) |
| `solar/panda_env/real_world/real_env_ptz.py` | `RealEnvPTZ`: `RealEnv` with the PTZ camera instead of RealSense, plus the 10-D action and PTZ state |
| `solar/panda_env/real_world/ptz_env.py` | Backend-independent PTZ env logic (`PTZEnvMixin`), held-key teleop, policy-input builder. Shared with the monometis variant. |
| `solar/panda_env/real_world/ptz_camera.py` | `PTZCamera` (capture, obs frames, MP4 recording), `PTZClient` (ZMQ), `find_obsbot_device()` |
| `~/Project/PTZ-Camera/PTZ-Camera/pyobsbot/ptz_server.py` | Pan/tilt/zoom server (runs in Docker) |
| `~/Project/PTZ-Camera/PTZ-Camera/pyobsbot/docker-run.sh` | Builds and runs the Docker image |
| `~/Project/PTZ-Camera/PTZ-Camera/pyobsbot/DOCUMENTATION.md` | Docs for the OBSBOT Python bindings |

**Polymetis / monometis:** the same variant for the polymetis backend is in `~/monometis/solar_polymetis/` (`collect_data_ptz.py`, `rollout_policy_ptz.py`). See `~/monometis/solar_polymetis/README_ptz.md`. Data format, training config and checkpoints are shared.

`panda_data_collect_mini.py` and `real_env_mini.py` are **unchanged**. The PTZ variant imports `_DMTacReceiver` and `_preflight_gelsight` from the mini script and subclasses `RealEnv`.

---

## 3. One-time setup

1. **Docker image** (has the SDK, Python 3.12, pyzmq):

   ```bash
   cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot
   ./docker-run.sh python3 -c "import obsbot, zmq; print('ok')"   # builds the image the first time
   ```

   If you built the image before `ptz_server.py` existed, rebuild it so it includes pyzmq: `docker rmi pyobsbot-runtime`, then run the command above again.

2. **Host Python**: the existing `deoxys` conda env already has everything (OpenCV 4.9, pyzmq, numpy). The host also needs `ffmpeg` with `libx264` (already installed: ffmpeg 4.2).

3. **Camera**: plug the OBSBOT into USB. Check it's visible:

   ```bash
   v4l2-ctl --list-devices      # look for "OBSBOT Tiny 2 Lite" -> /dev/videoN
   ```

   The device number changes when the camera re-enumerates (it moved from `video6` to `video7` during testing). The collector finds it by name, so you don't need to set it.

---

## 4. Running a collection session

**Terminal 1: PTZ server** (leave it running):

```bash
cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot
./docker-run.sh python3 ptz_server.py
```

Expected output:

```
[ptz] libdev 1.3.0; looking for camera...
[ptz] OBSBOT_RMOWLHI8051LXD (Tiny2Lite, fw 6.2.8.12)
[ptz] state (0.0, 0.0, 1.0); commands on tcp://*:5570, state on tcp://*:5571 at 10 Hz
```

At startup the server wakes the camera, turns **AI tracking off** (it would fight the commanded pose), and moves to pan 0 / tilt 0 / zoom 1. Stop it with `Ctrl-C`.

**Terminal 2: collector:**

```bash
cd ~/Project/solar
conda activate deoxys

# Vision (PTZ) + robot only
python panda_data_collect_ptz.py --output-dir ./data/ptz_example --tactile-sensor none

# With GelSight Mini
python panda_data_collect_ptz.py --output-dir ./data/ptz_gelsight --tactile-sensor gelsight \
  --gsrobotics /home/zhiyuan/Project/solar/gsrobotics

# With DM-Tac
python panda_data_collect_ptz.py --output-dir ./data/ptz_dmtac --tactile-sensor dmtac \
  --dmtac-endpoint tcp://127.0.0.1:5562

# Start the camera at a specific pose for this task (pan, tilt, zoom)
python panda_data_collect_ptz.py --output-dir ./data/ptz_example --tactile-sensor none \
  --ptz-init 10,15,1.2
```

A **"PTZ camera"** window shows `camera_0` (what goes into the replay buffer). The overlay shows the target and measured pan/tilt/zoom. It's green when PTZ state is fresh and red when it's stale. A red dot means recording.

**Before you start**, close anything else using the OBSBOT: an `ffplay` window, `pyobsbot/control.py`, or OBSBOT Center. Only one program can stream the video, and only one SDK client should control the gimbal.

---

## 5. Controls

Keys are read globally (pynput), so the terminal doesn't need focus.

| Key | Action |
|---|---|
| `a` | Start an episode. Refused if the tactile stream or the PTZ state isn't fresh. |
| `y` | End and save as **success** |
| `n` | End and save as **failure** |
| `Backspace` / `c` | Discard the running episode, or delete the last saved one |
| `z` | Zero the GelSight (not while recording) |
| `q` | Quit |
| `←` / `→` | Pan camera left / right (hold) |
| `↑` / `↓` | Tilt camera up / down (hold) |
| `=` / `-` | Zoom in / out (hold) |
| `h` | Camera target back to `--ptz-init` (a recorded action like any other) |
| `Space` | Increments `stage` (as in the mini collector) |
| SpaceMouse | Robot end-effector + gripper |

**Camera teleop is rate-based:** while a key is held, the target moves by `speed × 0.1 s` every control step (defaults: pan 30°/s, tilt 20°/s, zoom 0.5/s). So the same key hold always produces the same action sequence, whatever your keyboard's auto-repeat setting is.

**After each saved episode** the robot resets, and the camera goes back to `--ptz-init` (unless `--ptz-no-reset`), so every episode starts from the same view.

---

## 6. Command-line options

PTZ-specific options:

| Option | Default | Meaning |
|---|---|---|
| `--ptz-device` | `auto` | V4L2 index, `/dev/videoN`, or `auto` (find the OBSBOT by name) |
| `--ptz-capture` | `1920x1080` | Capture size, also the size of the full-res MP4 (MJPEG from the camera) |
| `--ptz-fps` | `30` | Capture / video frame rate (must be ≥ 10) |
| `--obs-resolution` | `640x360` | Size of `camera_0` in the replay buffer. 16:9 keeps the full field of view. Other aspect ratios are center-cropped. |
| `--video-crf` | `21` | H.264 quality of the MP4 (lower = better/larger) |
| `--ptz-init` | `0,0,1` | Camera pose `pan,tilt,zoom` at start and after every reset |
| `--ptz-no-reset` | off | Leave the camera where it is after an episode |
| `--ptz-pan-speed` | `30` | deg/s while ←/→ is held |
| `--ptz-tilt-speed` | `20` | deg/s while ↑/↓ is held |
| `--ptz-zoom-speed` | `0.5` | zoom ratio/s while `=`/`-` is held |
| `--ptz-zoom-max` | `2.0` | Upper zoom limit (Tiny 2 Lite: 2.0; Tiny 2: 4.0) |
| `--ptz-cmd-endpoint` | `tcp://127.0.0.1:5570` | Where the PTZ server listens for commands |
| `--ptz-state-endpoint` | `tcp://127.0.0.1:5571` | Where the PTZ server publishes state |
| `--ptz-stale-seconds` | `0.5` | PTZ state older than this counts as lost |

Unchanged from the mini collector: `--output-dir` (required), `--interface-cfg`, `--controller-type`, `--vendor-id`, `--product-id`, `--tactile-sensor {gelsight,dmtac,both,none}`, `--gsrobotics`, `--gelsight-*`, `--disable-gelsight`, `--dmtac-endpoint`, `--dmtac-stale-seconds`, `--robot-launch-timeout`, `--save-combined-video` (now PTZ + GelSight side by side).

`ptz_server.py` options:

| Option | Default | Meaning |
|---|---|---|
| `--rate` | `10` | State publish / command apply rate (Hz). One camera read takes about 75 ms, so the real maximum is about 13 Hz. |
| `--zoom-max` | `2.0` | Server-side zoom clamp |
| `--sn` | first camera | Pick a camera by serial number |
| `--no-home` | off | Don't move to 0/0/1 at start |
| `--keep-ai` | off | Don't turn AI tracking off at start |
| `--cmd-endpoint`, `--state-endpoint` | `tcp://*:5570`, `tcp://*:5571` | Bind addresses |

---

## 7. Saved data

```
<output-dir>/
├── replay_buffer.zarr/
│   ├── data/
│   │   ├── action            (T, 10)  float64   robot 7 + ptz target 3
│   │   ├── camera_0          (T, H, W, 3) uint8 RGB, --obs-resolution (default 360x640)
│   │   ├── ptz_state         (T, 3)   float32   measured pan, tilt, zoom
│   │   ├── ptz_timestamp     (T,)     float64   unix time of that PTZ reading
│   │   ├── robot_eef_pose    (T, 16)  ...       as in the mini collector
│   │   ├── robot_joint       (T, 7)
│   │   ├── stage             (T,)
│   │   ├── timestamp         (T,)
│   │   └── tactile_* / dmtac_*                  when a tactile sensor is enabled
│   └── meta/
│       ├── episode_ends
│       └── episode_success   (n_episodes,) bool
├── videos/<episode>/0.mp4                  full-res PTZ video (H.264, 1920x1080, 30 fps)
├── videos_timestamps/<episode>/0.npy       unix capture time of every MP4 frame (float64)
├── videos_tactile/<episode>/gelsight.mp4   GelSight video (if enabled)
└── videos_combined/<episode>/combined.mp4  if --save-combined-video
```

There is no `depth_0` (the PTZ camera has no depth).

The timestamp file is kept outside `videos/` because the training loader expects only numbered MP4 files there.

**Loading an episode:**

```python
import numpy as np, cv2
from solar.panda_env.common.replay_buffer import ReplayBuffer

rb = ReplayBuffer.create_from_path("data/ptz_example/replay_buffer.zarr", mode="r")
ep = rb.get_episode(0)
robot_action = ep["action"][:, :7]
ptz_target   = ep["action"][:, 7:10]   # pan, tilt, zoom commanded
ptz_state    = ep["ptz_state"]         # pan, tilt, zoom measured
images       = ep["camera_0"]          # (T, 360, 640, 3) RGB
success      = rb.meta["episode_success"][0]

# Full-res frame closest to step i
frame_t = np.load("data/ptz_example/videos_timestamps/0/0.npy")
i = 10
j = int(np.argmin(np.abs(frame_t - ep["timestamp"][i])))
cap = cv2.VideoCapture("data/ptz_example/videos/0/0.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, j)
ok, frame_bgr = cap.read()
```

**Reusing an output directory:** the collector appends to an existing `replay_buffer.zarr` only if that data was recorded by this collector with the same action size (10), the same `camera_0` size and the same tactile setup. Otherwise it stops with a message, so use a new `--output-dir`. RealSense datasets from `panda_data_collect_mini.py` can't be mixed with PTZ datasets.

---

## 8. Action and state definitions

| Index | Action | Unit |
|---|---|---|
| 0–2 | Robot translation (SpaceMouse, OSC_YAW scaling) | as in the mini collector |
| 3–5 | Robot rotation | as in the mini collector |
| 6 | Gripper (-1.0 open / -0.04 close) | |
| **7** | **PTZ target pan** | degrees, + = left, clamped to ±130 |
| **8** | **PTZ target tilt** | degrees, + = down, − = up, clamped to ±85 |
| **9** | **PTZ target zoom** | ratio, clamped to 1.0 … `--ptz-zoom-max` |

| State key | Meaning |
|---|---|
| `ptz_state[0]` | measured pan (gimbal yaw motor angle), deg |
| `ptz_state[1]` | measured tilt (gimbal pitch motor angle), deg |
| `ptz_state[2]` | measured zoom ratio |

Notes:

- The robot part is a **delta** command (SpaceMouse). The PTZ part is an **absolute target**. Policies should usually predict the PTZ target directly, or a delta you convert with `target = ptz_state + delta`.
- The camera lags its target: about 0.3–0.5 s for a 20° move. During fast camera motion, `ptz_state` and `action[7:10]` differ, which is expected. Use `ptz_state` as the proprioceptive input.
- Angles are the SDK's motor angles. 0/0 is the camera's mechanical centre, not a calibrated pose relative to the robot. If the camera is moved on its mount, old and new datasets won't match.

---

## 9. Timing and synchronisation

- The control loop runs at **10 Hz**. Each step, `camera_0` is the newest frame captured before the step's observation time. Frames are captured at 30 fps, so a frame is at most about 33 ms old plus USB latency.
- `ptz_state` is the newest PTZ reading, published at about 10 Hz. Its age is in `ptz_timestamp` and was 20–60 ms in testing.
- All clocks are the same host clock: the Docker container shares the kernel clock, and `time.time()` is used everywhere.
- The full-res MP4 is written at a nominal 30 fps. If the camera drops a frame, the MP4 has no gap but the timestamp file does. **Always align MP4 frames through `videos_timestamps/<ep>/0.npy`**, not by frame index × 1/30.
- PTZ commands are sent immediately when an action is executed. Robot waypoints are scheduled one step ahead (as in `RealEnv`), so the camera starts moving about 0.1–0.2 s earlier than the arm's matching waypoint. That is small compared with the camera's own lag.

---

## 10. The PTZ server and its ZMQ protocol

Any program can drive the camera, not just the collector. JSON over ZMQ:

**Commands**: `PUSH` to `tcp://127.0.0.1:5570`:

```json
{"cmd": "target", "pan": 10.0, "tilt": -5.0, "zoom": 1.2}   // absolute; any subset of keys
{"cmd": "home"}                                             // 0, 0, 1
{"cmd": "ai", "mode": "human"}                              // none | group | human | hand | whiteboard | desk
```

**State**: `SUB` to `tcp://127.0.0.1:5571`:

```json
{"pan": 9.8, "tilt": -5.0, "zoom": 1.2, "target": [10.0, -5.0, 1.2],
 "t": 1797018667.44, "seq": 1234, "ok": true}
```

Minimal client (or use `PTZClient` from `ptz_camera.py`):

```python
from solar.panda_env.real_world.ptz_camera import PTZClient
ptz = PTZClient()
ptz.wait_ready()
ptz.send_target(pan=20, tilt=-10, zoom=1.5)
state, t = ptz.state()        # array([pan, tilt, zoom]), unix time
ptz.close()
```

The server only forwards target changes larger than 0.05° / 0.005 zoom. If it finds the tilt stuck past ±88° (see section 12), it nudges the gimbal back into range and resends the target.

---

## 11. Using the env from your own code

`RealEnvPTZ` has the same interface as `RealEnv`, so inference scripts can switch to it:

```python
from solar.panda_env.real_world.real_env_ptz import RealEnvPTZ, ACTION_DIM   # ACTION_DIM == 10

with RealEnvPTZ(output_dir="data/eval_ptz", obs_image_resolution=(640, 360),
                enable_gelsight=False, args=args, shm_manager=shm) as env:
    obs = env.get_obs()        # camera_0 (2,360,640,3), ptz_state (2,3), robot_eef_pose, ...
    env.exec_actions(actions=actions_Nx10, timestamps=ts)   # robot gets [:7], camera gets [7:10]
```

`exec_actions` raises `ValueError` if the actions aren't `(N, 10)`. A policy trained on PTZ data must output all 10 values.

---

## 11b. Inference (policy rollout)

`panda_inference_dp_ptz.py` runs a Diffusion Policy checkpoint trained on PTZ data. Each step, the policy sees `camera_0`, the robot state, `ptz_state` and any tactile keys in its `shape_meta`. It outputs 10-D actions: the robot gets `[:7]` and the camera gets `[7:10]`.

```bash
# Terminal 1: PTZ server (as for collection)
cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot && ./docker-run.sh python3 ptz_server.py

# Terminal 2
cd ~/Project/solar && conda activate deoxys
python panda_inference_dp_ptz.py -i path/to/checkpoint.ckpt -o data/inference/ptz_eval --tactile-sensor none
```

### Keys

| Key | Action |
|---|---|
| `b` | Start the policy (refused if PTZ state is stale) |
| `h` | Back to human control. The camera target continues from where the camera is now. |
| `a` | Start recording a rollout |
| `y` / `n` | Save the recording as **success** / **failure**, stop the policy, reset robot + camera |
| `c` | Discard the recording (if any), stop the policy, reset robot + camera |
| `p` | Camera to `--ptz-init` (human control only) |
| arrows, `=` / `-` | Pan/tilt, zoom (human control only) |
| `q` | Quit |

The keys differ from the collector: there `h` homes the camera, here `h` means human control (as in `panda_inference_dp_mini.py`) and `p` homes the camera.

Recorded rollouts use exactly the collector's format (section 7), so success rates can be read from `meta/episode_success`, and rollouts can be replayed or added to training data. The mini inference script never saves its rollouts. This one does when you press `y`/`n`.

### Options

| Option | Default | Meaning |
|---|---|---|
| `-i/--input` | (required) | Checkpoint (`.ckpt`) |
| `-o/--output` | `data/inference/output_ptz` | Where rollouts are recorded |
| `--device` | `cuda:0` | Torch device |
| `--steps-per-inference` | whole chunk | Actions executed from each predicted chunk before predicting again |
| `--max-duration` | `60` | Stop the policy after this many seconds |
| `--ptz-mode` | `policy` | `fixed` ignores the policy's camera outputs and holds `--ptz-init`. Use it as an ablation: "does moving the camera help?" |
| `--ptz-init` | `0,0,1` | Camera pose at start / reset. It's also used for 7-D policies. |
| `--obs-resolution` | `640x360` | `camera_0` size from the env. Use the collection value. The image is then resized to the policy's `shape_meta` exactly as in `get_real_obs_dict`. |
| `--frequency` | `10` | Control rate. Keep it equal to the collection rate. |

Tactile, SpaceMouse and other PTZ options are the same as in the collector.

### What it checks at startup

- **Action size:** 10 (robot + camera) is used as is. 7 (a policy trained without camera actions) works with the camera held at `--ptz-init`. Anything else is refused.
- **Inputs:** every key in the policy's `shape_meta['obs']` must exist in the env's observations, or the script exits with the list of missing keys (e.g. `tactile_image` with `--tactile-sensor none`). `ptz_state` and other low-dim keys are passed to the policy as `float32 (T, *shape)`. The shared `get_real_obs_dict` only handles images and `robot_eef_pose`, so the script adds the rest.
- **Warm-up:** one inference runs before the loop. Its time is printed, so slow GPU initialisation doesn't happen in the middle of a rollout.

### Timing

Actions are executed one per control step from the predicted chunk. A new chunk is predicted when the current one runs out. If inference makes a step late, the action is scheduled one step from now, and the loop clock resynchronises instead of trying to catch up. Camera targets are sent at once (the camera lags about 0.4 s on large moves). Train with `n_action_steps` large enough that the camera can reach a target before it changes.

### Training

See section 11c.

---

## 11c. Training (Diffusion Policy)

Files, all in `third_party/diffusion_policy/diffusion_policy/`:

| File | Role |
|---|---|
| `config/train_diffusion_unet_real_ptz_workspace.yaml` | Training config: UNet Diffusion Policy with a ResNet18 encoder, otherwise the same as `train_diffusion_unet_real_image_workspace.yaml` |
| `config/task/real_ptz_image.yaml` | Task: `shape_meta` (inputs and 10-D action) and the dataset |
| `dataset/real_ptz_image_dataset.py` | `RealPTZImageDataset`, the loader for PTZ data |

### Run

```bash
cd ~/Project/solar/third_party/diffusion_policy
conda activate disasm        # see "Python environment" below
python train.py --config-name=train_diffusion_unet_real_ptz_workspace \
    task.dataset_path=/home/zhiyuan/Project/solar/data/ptz_example
```

`task.dataset_path` is required: the output dir of `panda_data_collect_ptz.py`, as an absolute path. Checkpoints go to `data/outputs/<date>/<time>_train_diffusion_unet_ptz_real_ptz_image/checkpoints/`. Use `latest.ckpt` (or a top-k one) with `panda_inference_dp_ptz.py -i`.

Useful overrides:

| Override | Default | |
|---|---|---|
| `task.dataset.only_success` | `True` | Train on `[y]` episodes only. Set `False` to also use failures. |
| `task.dataset.val_ratio` | `0.05` | Held-out episodes for validation loss |
| `task.image_shape` | `[3,180,320]` | Policy image size. 16:9 matches the camera. If you change it, also change `policy.obs_encoder.resize_shape` / `crop_shape`. |
| `n_obs_steps`, `horizon`, `n_action_steps` | `2`, `16`, `8` | As in the RealSense config. 8 action steps = 0.8 s, enough for the camera's ~0.4 s lag. |
| `training.num_epochs` | `600` | |
| `dataloader.batch_size` | `64` | Lower it if the 10 GB RTX 3080 runs out of memory |
| `training.device` | `cuda:0` | |
| `logging.mode` | `online` | wandb project `diffusion_policy_ptz`. Use `disabled` for no wandb. |

### What the model sees

```yaml
obs:
  camera_0:       [3, 180, 320]   rgb      PTZ image (from the replay buffer's 640x360 camera_0)
  robot_eef_pos:  [3]             low_dim  from robot_eef_pose
  robot_eef_quat: [4]             low_dim  from robot_eef_pose (x, y, z, w)
  ptz_state:      [3]             low_dim  measured pan, tilt, zoom
action: [10]                               robot 7 + PTZ target pan, tilt, zoom
```

All low-dim inputs and every action dimension are range-normalised per dimension (fitted on the data). So pan/tilt in degrees, zoom ratio and robot deltas are all on the same scale for the network. The inference script derives `robot_eef_pos`/`robot_eef_quat` from the live `robot_eef_pose` the same way, and resizes `camera_0` with the same transform.

### Why a new dataset class

The stock `RealImageDataset` (used by `task/real_image.yaml`) doesn't fit PTZ data:

1. **It breaks with more than one low-dim key.** Inside its per-key loop it deletes `robot_eef_pos`/`robot_eef_quat`, so adding `ptz_state` raises `KeyError`.
2. **It reads images by re-decoding `videos/<ep>/0.mp4`,** picking frame `i·dt` and assuming a constant frame rate. For PTZ data that means decoding 1080p video, and a dropped camera frame shifts every later image against its action. `RealPTZImageDataset` uses the replay buffer's `camera_0`, which the collector already aligned to each step.
3. **It trains on failed episodes too.** The PTZ dataset uses `meta/episode_success` (`only_success`).
4. **Its cache key is only `shape_meta`,** so after collecting more episodes it silently reuses the old cache. The PTZ cache key also includes the episode list. The cache is `<dataset>/ptz_cache_<hash>.zarr.zip`, and old ones can be deleted.

`RealImageDataset` and the existing configs are unchanged.

### Python environment

Training needs `numba` (used by the sequence sampler). On this PC, **`numba` is broken in the `deoxys` env** (`SystemError: initialization of _internal failed`), and that breaks every Diffusion Policy image dataset there, including the stock one. The **`disasm`** env has a working stack (torch 2.5, numba 0.56, diffusers, zarr, imagecodecs). Use it for training. Collection and inference stay in `deoxys` (they don't import numba).

### Tested

Collected 4 episodes (3 success, 1 failure) with the real camera, PTZ server and a stand-in robot. Then:
- Trained 3 epochs with this config in `disasm`: cache built, failure excluded, loss 0.254 → 0.230 → 0.179.
- Loaded `latest.ckpt` with `panda_inference_dp_ptz.py`'s loader in `deoxys`, and predicted from a live PTZ observation: inputs `camera_0 (2,3,180,320)`, `robot_eef_pos (2,3)`, `robot_eef_quat (2,4)`, `ptz_state (2,3)`, output chunk `(8, 10)`.

A full-length training run on real demonstrations has not been done.

---

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `No PTZ state on tcp://127.0.0.1:5571 within 10 s` | `ptz_server.py` isn't running, or crashed. Start it (section 4) and check its terminal. |
| `PTZ camera /dev/videoN sent no frames` | Another program has the video stream (ffplay, `control.py`, OBSBOT Center, a browser). Close it. |
| `No OBSBOT camera in /sys/class/video4linux` | Camera unplugged or still enumerating. Check `v4l2-ctl --list-devices`. |
| `camera gave (w, h), asked for (1920, 1080)` | That mode isn't available. Check `v4l2-ctl -d /dev/videoN --list-formats-ext` and pass `--ptz-capture`. |
| `[ptz] no OBSBOT camera found` (server) | USB not visible in the container, or another SDK client (`control.py`) holds the camera. Quit it and replug if needed. |
| Overlay red / "No fresh PTZ state" on `a` | Server stalled or stopped. Check its log. Episodes recorded while stale print a `[WARN]` when saved, so delete them with Backspace. |
| Tilt doesn't move, measured tilt ≈ -90.5 | After waking from sleep, the Tiny 2 Lite can rest just past its -90° limit and then ignores absolute tilt. The server detects this at start and during operation, and nudges it back. If it persists, restart the server. |
| Camera drifts / moves on its own | AI tracking is on. The server turns it off at start unless `--keep-ai`. Or another app is controlling the camera. |
| `dropped N (encoder too slow)` after an episode | The CPU couldn't encode 1080p in real time. Use `--video-crf 23`, a smaller `--ptz-capture`, or close other heavy processes. |
| `... was not recorded by this PTZ collector with the same settings` | The output dir has data with a different action size, image size or tactile setup. Use a new `--output-dir`. |
| Arrow keys don't move the camera | pynput needs an X session (same as the existing key bindings). Check that the other keys (`a`, `q`) work. |
| `glx` / `nvidia-drm` messages in the server | Harmless (no GPU driver inside the container). |

---

## 13. Known limitations

- The camera can't follow a target exactly at 10 Hz. Expect smoothing and about 0.4 s lag on large moves (pan test: commanded ±14.9° sine, measured ±12.8°).
- `ptz_state` comes at about 10 Hz from the SDK and isn't interpolated to the frame time.
- Pan/tilt are relative to the camera's own mechanical zero. There's no camera-to-robot calibration.
- Tested without the robot (a stand-in controller replaced `LowLevelPanda`): PTZ server ↔ client, video capture, MP4 recording, replay-buffer contents, success labels, episode delete, and the dataset-compatibility check. The first run on the real Panda should be a short test episode.
- The inference script was tested end to end with a dummy policy (no PTZ checkpoint exists yet), a stand-in robot, the real camera and the PTZ server: input shapes, the 10-D action split, the camera following policy targets, saving a labelled rollout, reset, and the startup checks. It has not run a trained model on the real robot.
