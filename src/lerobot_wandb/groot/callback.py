"""Optional Transformers callback. Import it in the GR00T training environment."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import TrainerCallback

VIDEO_KEY = "valid/trajectory_video"


class HoldoutVideoCallback(TrainerCallback):
    """Log the same SO-101 demonstration and its predictions at optimizer-step intervals."""

    def __init__(self, config, *, every_steps=None):
        self.config = Path(config).resolve(strict=True)
        if every_steps is not None and (type(every_steps) is not int or every_steps < 1):
            raise ValueError("every_steps must be a positive integer")
        self.every_steps = every_steps

    def on_step_end(self, args, state, control, **kwargs):
        if self.every_steps and state.global_step % self.every_steps == 0:
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero or (self.every_steps and state.global_step % self.every_steps):
            return
        import torch
        import wandb

        run = wandb.run
        if run is None:
            raise RuntimeError("Enable W&B in the trainer before registering HoldoutVideoCallback")
        step = state.global_step
        checkpoint = Path(args.output_dir) / f"checkpoint-{step}"
        env = os.environ.copy()
        env["WANDB_MODE"] = "disabled"
        if torch.cuda.is_available():
            visible = env.get("CUDA_VISIBLE_DEVICES")
            devices = visible.split(",") if visible else list(map(str, range(torch.cuda.device_count())))
            env["CUDA_VISIBLE_DEVICES"] = devices[torch.cuda.current_device()]
            torch.cuda.empty_cache()
        with TemporaryDirectory() as directory:
            video = Path(directory) / "trajectory.mp4"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("video.py")),
                    "--config",
                    str(self.config),
                    "--checkpoint",
                    str(checkpoint),
                    "--output",
                    str(video),
                    "--step",
                    str(step),
                ],
                check=True,
                env=env,
            )
            run.define_metric(VIDEO_KEY, step_metric="train/global_step")
            run.log({"train/global_step": step, VIDEO_KEY: wandb.Video(str(video), format="mp4")})
