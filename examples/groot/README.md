# Compare recorded and predicted SO-101 movement

[日本語](./README.ja.md)

The left arm and gripper replay measured joint positions from one episode held out of training. On the right, GR00T receives the camera images, task instruction and joint state from that episode. The video plays each decoded action chunk in sequence and queries the policy again with recorded observations at the next chunk boundary.

### 1. Configure the episode and joint units once

In this directory's `holdout.json`, set the GR00T version (`"1.7"` or `"1.5"`), path to a native GR00T-compatible held-out dataset and episode ID. Relative paths resolve against their respective JSON files. Use SO-101 data with five `single_arm` joints and one `gripper` joint and decoded absolute joint targets. The defaults are `new_embodiment` and, on N1.5, `so100`. Override `embodiment` and the N1.5 `data_config` when training uses a different configuration.

Obtain the SO-101 meshes and MJCF from this directory:

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
git -C mujoco_menagerie sparse-checkout set robotstudio_so101
git -C mujoco_menagerie checkout 79a68d43c43bf2a2b281495be4c0fe7759506db2
```

In `calibration.json`, list shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper in that order. The convention is `dataset value = MJCF radians * scale + offset`. The example values apply to radians recorded in the MJCF coordinate system. Supply the recording calibration and verify the direction of gripper travel for physical hardware.

Use your existing GR00T CUDA environment with `mujoco>=3.8,<4`, `Pillow>=10.1` and an FFmpeg executable with libx264. Make the companion source importable in that environment:

```bash
python -m pip install 'mujoco>=3.8,<4' 'Pillow>=10.1'
export PYTHONPATH="/absolute/path/to/lerobot-wandb/src${PYTHONPATH:+:$PYTHONPATH}"
```

### 2. Preview one saved checkpoint

Run the companion CLI in its own environment. It calls the chosen GR00T interpreter for native inference and rendering:

```bash
lerobot-wandb groot video --config ./holdout.json \
  --groot-python /path/to/groot-env/bin/python \
  --checkpoint /path/to/checkpoint-500 --step 500 --output ./preview.mp4
```

### 3. Log every 500 training steps

Enable ordinary W&B training logging. After creating the Trainer, register the callback after GR00T's `CheckpointFormatCallback` in `gr00t/experiment/experiment.py` (N1.7) or `gr00t/experiment/runner.py` (N1.5):

```python
from lerobot_wandb.groot.callback import HoldoutVideoCallback

trainer.add_callback(HoldoutVideoCallback("/absolute/path/to/holdout.json", every_steps=500))
```

At steps 500, 1000, 1500 and so on, the trainer saves the checkpoint, runs inference and encodes the video before continuing training. Other scheduled checkpoints do not trigger videos. Omit `every_steps` to follow the trainer's existing save schedule. The inference subprocess needs room for a second copy of the model on the training GPU.

Open **Charts** in the training run and play `valid/trajectory_video`. The prediction pane labels each checkpoint with its optimizer step, such as “Step 500”. The W&B media panel uses the run's logging step, so its step number can differ from the one in the video.

In a manually configured project **Workspace**, use **Add panels** to add a **Media Browser** and select `valid/trajectory_video`. If the trainer logs `train/loss` and `valid/loss`, set the x-axis of their line plots to `train/global_step` to read the loss at the optimizer step shown in each video.
