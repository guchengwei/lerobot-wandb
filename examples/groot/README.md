# Compare recorded and predicted SO-101 movement

[日本語](./README.ja.md)

The left arm and gripper move through measured joint positions from one episode kept out of training. On the right, GR00T sees that episode's camera images, task instruction, and joint state. The video plays each decoded action chunk in order. At the next chunk, it asks the policy again with the recorded observations.

### 1. Configure the episode and joint units once

In this directory's `holdout.json`, set the GR00T version (`"1.7"` or `"1.5"`), the path to a native GR00T-compatible held-out dataset, and the episode ID. Relative paths resolve against their respective JSON files. Use SO-101 data with five `single_arm` joints and one `gripper` joint, and decoded absolute joint targets. The defaults are `new_embodiment` and, on N1.5, `so100`. If training used another configuration, set `embodiment` and the N1.5 `data_config` in the JSON.

Get the SO-101 meshes and MJCF from this directory:

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
git -C mujoco_menagerie sparse-checkout set robotstudio_so101
git -C mujoco_menagerie checkout 79a68d43c43bf2a2b281495be4c0fe7759506db2
```

In `calibration.json`, list shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, and gripper, in that order. The conversion is `dataset value = MJCF radians * scale + offset`. The example values fit radians recorded in the MJCF coordinate system. On a physical robot, use the calibration from recording and check which way the gripper travels.

Use your GR00T CUDA environment. It needs `mujoco>=3.8,<4`, `Pillow>=10.1`, and an FFmpeg executable with libx264. Add this repository's source so that environment can import it:

```bash
python -m pip install 'mujoco>=3.8,<4' 'Pillow>=10.1'
export PYTHONPATH="/absolute/path/to/lerobot-wandb/src${PYTHONPATH:+:$PYTHONPATH}"
```

### 2. Preview one saved checkpoint

Run the companion CLI from its own environment. The command calls the GR00T interpreter you name. That interpreter runs inference and writes the MP4:

```bash
lerobot-wandb groot video --config ./holdout.json \
  --groot-python /path/to/groot-env/bin/python \
  --checkpoint /path/to/checkpoint-500 --step 500 --output ./preview.mp4
```

### 3. Log every 500 training steps

Turn on GR00T's usual W&B logging. After the Trainer is created, add the callback after GR00T's `CheckpointFormatCallback`. In N1.7 the call is in `gr00t/experiment/experiment.py`. In N1.5 it is in `gr00t/experiment/runner.py`.

```python
from lerobot_wandb.groot.callback import HoldoutVideoCallback

trainer.add_callback(HoldoutVideoCallback("/absolute/path/to/holdout.json", every_steps=500))
```

At steps 500, 1000, 1500, and so on, the trainer saves the checkpoint, runs inference, and encodes the video before training continues. Checkpoints saved at other steps do not add a video. Leave out `every_steps` to follow the trainer's existing save schedule. The inference process loads a second copy of the model onto the training GPU.

Open **Charts** on the training run and play `valid/trajectory_video`. The prediction pane labels the checkpoint with its optimizer step, such as "Step 500". The W&B media panel shows the run's logging step, which can differ from the number in the video.

If the project **Workspace** is arranged by hand, use **Add panels**, add a **Media Browser**, and select `valid/trajectory_video`. When the trainer logs `train/loss` and `valid/loss`, set each line plot's x-axis to `train/global_step`. The plotted loss then matches the optimizer step printed in the video.
