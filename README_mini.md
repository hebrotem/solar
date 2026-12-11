# A Multi-Modal Robot Learning Interface for Multiple Hardware Platforms

## Mini Panda Multimodal Data Collection

Use `panda_data_collect_mini.py` to collect synchronized Panda robot state, RealSense RGB/depth frames, GelSight Mini tactile data, and/or DM-Tac data.

### Requirements

- Franka/Panda robot and Deoxys controller
- Deoxys Conda environment
- Intel RealSense camera
- GelSight Mini SDK and camera for GelSight mode
- DM-Tac publisher on the configured ZeroMQ endpoint for DM-Tac mode
- SpaceMouse

### Commands

```bash
cd /home/zhiyuan/Project/solar
conda activate deoxys

# GelSight only
python panda_data_collect_mini.py \
  --output-dir ./data/example_gelsight \
  --tactile-sensor gelsight \
  --gsrobotics /home/zhiyuan/Project/solar/gsrobotics

# DM-Tac only
python panda_data_collect_mini.py \
  --output-dir ./data/example_dmtac \
  --tactile-sensor dmtac \
  --dmtac-endpoint tcp://127.0.0.1:5562

# GelSight and DM-Tac together
python panda_data_collect_mini.py \
  --output-dir ./data/example_both \
  --tactile-sensor both

# Vision and robot only
python panda_data_collect_mini.py \
  --output-dir ./data/example_vision \
  --tactile-sensor none

# Optional side-by-side RealSense + GelSight preview
python panda_data_collect_mini.py \
  --output-dir ./data/example_gelsight \
  --tactile-sensor gelsight \
  --save-combined-video
```

### Controls

- `a`: start an episode
- `y`: finish and save as success
- `n`: finish and save as failure
- `Backspace` or `c`: discard the running episode or delete the last episode
- `z`: zero the GelSight Mini reference while unloaded
- `q`: quit

### Saved Data

Zarr output:

```text
<output-dir>/replay_buffer.zarr
```

Main keys:

- `camera_0`: aligned RealSense RGB frames
- `depth_0`: aligned RealSense depth frames
- `robot_eef_pose`: end-effector state
- `robot_joint`: joint state
- `action`: Panda actions
- `stage`: teleoperation stage
- `timestamp`: episode timestamps
- `tactile_image`: GelSight RGB frames
- `tactile_shear3d`: GelSight shear/deformation data
- `tactile_markers`: GelSight marker positions
- `tactile_depth`: GelSight depth, when enabled
- `dmtac_raw`, `dmtac_depth`, `dmtac_shear`, `dmtac_timestamp`: DM-Tac streams

Episode labels:

```text
replay_buffer.zarr/meta/episode_success
```

Videos:

```text
<output-dir>/videos/<episode-id>/0.mp4
<output-dir>/videos_tactile/<episode-id>/gelsight.mp4
<output-dir>/videos_combined/<episode-id>/combined.mp4
```

The combined preview requires `--save-combined-video`.

### Training Notes

- Diffusion Policy can train directly from RGB frame arrays and robot actions.
- IDQL/offline-RL can use `episode_success` for success filtering or terminal rewards.
- The collector does not automatically add per-step `reward` or `done` arrays.

### Troubleshooting

- If GelSight is absent, reseat the cable and verify `/dev/v4l/by-id/*GelSight*video-index0`.
- If RealSense is absent, close `realsense-viewer` and verify `lsusb -d 8086:0ad3`.
- For a new tactile configuration, use a new `--output-dir`.
- Use `--tactile-sensor none` to collect vision and robot data without tactile hardware.

## Existing Basic Usage

```console
python scripts/panda_data_collect_sm.py
```

## TODO

1. Test Franka Panda.
2. Integrate UR5.
3. Integrate Aloha.
