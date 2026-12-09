"""Replay a held-out SO-101 demonstration with the installed NVIDIA GR00T policy."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def _joints(arm, gripper):
    if arm.ndim != 2 or arm.shape[1] != 5 or gripper.shape != (len(arm), 1):
        raise ValueError("Expected five SO-101 arm joints and one gripper joint per frame")
    return np.concatenate((arm, gripper), axis=1)


def _predict(config, measured, query):
    offsets = list(config["action"].delta_indices)
    if not offsets or offsets != list(range(len(offsets))):
        raise ValueError("This replay requires consecutive action targets starting at the observation frame")
    for key, modality in config.items():
        if key != "action" and any(offset > 0 for offset in modality.delta_indices):
            raise ValueError(f"Future observations in the {key} modality would leak the demonstration")
    prediction = np.empty_like(measured, dtype=np.float32)
    for start in range(0, len(measured), len(offsets)):
        chunk = query(start)
        if chunk.shape != (len(offsets), 6):
            raise ValueError(f"Policy returned {chunk.shape}, expected ({len(offsets)}, 6)")
        count = min(len(chunk), len(measured) - start)
        prediction[start : start + count] = chunk[:count]
    return prediction


def _n17(checkpoint, dataset, episode, embodiment):
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.utils import parse_observation_gr00t
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    tag = EmbodimentTag.resolve(embodiment)
    policy = Gr00tPolicy(tag, str(checkpoint), device="cuda")
    config = policy.get_modality_config()
    observations = {k: v for k, v in config.items() if k != "action"}
    loader = LeRobotEpisodeLoader(str(dataset), config)
    index = next(
        (i for i, row in enumerate(loader.episodes_metadata) if row["episode_index"] == episode), None
    )
    if index is None:
        raise ValueError(f"Episode {episode} is absent from {dataset}")
    trajectory = loader[index]
    measured = _joints(np.stack(trajectory["state.single_arm"]), np.stack(trajectory["state.gripper"]))

    def query(start):
        sample = extract_step_data(trajectory, start, observations, tag, allow_padding=True)
        inputs = {f"state.{k}": v for k, v in sample.states.items()}
        inputs.update({f"video.{k}": np.asarray(v) for k, v in sample.images.items()})
        inputs.update(dict.fromkeys(config["language"].modality_keys, sample.text))
        actions, _ = policy.get_action(parse_observation_gr00t(inputs, config))
        return _joints(actions["single_arm"][0], actions["gripper"][0])

    return measured, _predict(config, measured, query)


def _n15(checkpoint, dataset, episode, embodiment, data_config):
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.experiment.data_config import load_data_config
    from gr00t.model.policy import Gr00tPolicy

    settings = load_data_config(data_config)
    policy = Gr00tPolicy(
        model_path=str(checkpoint),
        modality_config=settings.modality_config(),
        modality_transform=settings.transform(),
        embodiment_tag=embodiment,
        device="cuda",
    )
    config = policy.get_modality_config()
    loader = LeRobotSingleDataset(
        dataset_path=dataset,
        modality_configs=config,
        video_backend="torchvision_av",
        transforms=None,
        embodiment_tag=embodiment,
    )
    trajectory = loader.get_trajectory_data(episode)

    def recorded(key):
        meta = loader.lerobot_modality_meta.state[key]
        values = np.stack(trajectory[meta.original_key or key])
        return values.reshape(len(trajectory), -1)[:, meta.start : meta.end]

    measured = _joints(recorded("single_arm"), recorded("gripper"))

    def query(start):
        step = loader.get_step_data(episode, start)
        actions = policy.get_action(
            {key: value for key, value in step.items() if not key.startswith("action.")}
        )
        return _joints(actions["action.single_arm"], actions["action.gripper"])

    return measured, _predict(config, measured, query)


def render(config_path, checkpoint, output, step=None):
    from transformers import set_seed

    # Running this file by path keeps the companion environment's site-packages
    # out of the native GR00T interpreter used by the CLI.
    if __package__:
        from .render import write_trajectory_pair
    else:
        from render import write_trajectory_pair

    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")

    path = Path(config_path).resolve()
    cfg = json.loads(path.read_text())
    dataset = (path.parent / cfg["holdout"]).resolve()
    calibration = (path.parent / cfg["calibration"]).resolve()
    version = cfg["version"]
    episode = cfg.get("episode", 0)
    if type(episode) is not int or episode < 0:
        raise ValueError("episode must be a nonnegative episode ID")
    if version not in ("1.5", "1.7"):
        raise ValueError('version must be "1.5" or "1.7"')
    fps = json.loads((dataset / "meta/info.json").read_text())["fps"]
    embodiment = cfg.get("embodiment", "new_embodiment")
    set_seed(42)
    args = (Path(checkpoint).resolve(), dataset, episode, embodiment)
    if version == "1.7":
        measured, predicted = _n17(*args)
    else:
        measured, predicted = _n15(*args, cfg.get("data_config", "so100"))
    title = f"GR00T N{version} prediction"
    if step is not None:
        title += f"  /  Step {step}"
    write_trajectory_pair(output, measured, predicted, calibration, fps, episode, title)


def add_video_arguments(parser):
    parser.add_argument(
        "--config", required=True, type=Path, help="Holdout and joint calibration settings (JSON)"
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Saved native GR00T checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="Destination MP4")
    parser.add_argument("--step", type=int, help="Training step to display in the right panel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_video_arguments(parser)
    args = parser.parse_args()
    render(args.config, args.checkpoint, args.output, args.step)
