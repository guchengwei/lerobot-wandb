# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Render synchronized measured and predicted SO-101 joint trajectories."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL = (600, 448)
HEADER = 52
SIZE = (2 * PANEL[0], PANEL[1] + HEADER)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def paired_frames(measured, predicted, calibration, episode, model_label):
    """Replay measured joint positions and decoded joint targets in the same fixed view."""
    import mujoco as mj

    path = Path(calibration)
    cfg = json.loads(path.read_text())
    scale = np.asarray(cfg["scale"], dtype=float)
    offset = np.asarray(cfg["offset"], dtype=float)
    if (
        tuple(cfg["joint_names"]) != JOINTS
        or scale.shape != (6,)
        or offset.shape != (6,)
        or not np.isfinite(scale).all()
        or not np.isfinite(offset).all()
        or np.any(scale == 0)
    ):
        raise ValueError("Expected six calibrated SO-101 joints and nonzero scales")
    if (
        measured.ndim != 2
        or measured.shape != predicted.shape
        or measured.shape[1] != 6
        or not np.isfinite(measured).all()
        or not np.isfinite(predicted).all()
        or not len(measured)
    ):
        raise ValueError("Expected aligned, finite, nonempty SO-101 trajectories")
    scene = mj.MjSpec.from_file(str((path.parent / cfg["mjcf"]).resolve()))
    if not any(geom.type == mj.mjtGeom.mjGEOM_PLANE for geom in scene.geoms):
        scene.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_PLANE,
            pos=[0, 0, scene.body("base").pos[2] - 0.003],
            size=[0, 0, 0.01],
            rgba=[0.19, 0.22, 0.25, 1],
            contype=0,
            conaffinity=0,
        )
    scene.worldbody.add_light(
        pos=[0.15, 0.35, 1.0], dir=[-0.1, -0.35, -1], diffuse=[0.46, 0.46, 0.46], castshadow=True
    )
    if not any(texture.type == mj.mjtTexture.mjTEXTURE_SKYBOX for texture in scene.textures):
        scene.add_texture(
            type=mj.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
            width=64,
            height=384,
            rgb1=[0.12, 0.15, 0.18],
            rgb2=[0.23, 0.26, 0.29],
        )
    model = scene.compile()
    model.vis.headlight.ambient[:] = [0.32] * 3
    model.vis.headlight.diffuse[:] = [0.45] * 3
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    indices = [model.joint(key).qposadr[0] for key in JOINTS]
    camera = mj.MjvCamera()
    camera.lookat[:] = data.xpos[model.body("base").id] + [0.095, 0, 0.135]
    camera.azimuth, camera.elevation, camera.distance = 104, -19, 0.65
    options = mj.MjvOption()
    options.geomgroup[3:5] = 0  # Menagerie collision meshes
    options.sitegroup[:] = 0
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 23)
    except OSError:
        font = ImageFont.load_default(size=23)
    header = Image.new("RGB", SIZE, "#161b21")
    draw = ImageDraw.Draw(header)
    draw.text((18, 12), f"Recorded  /  Episode {episode}", font=font, fill="white")
    draw.text((PANEL[0] + 18, 12), model_label, font=font, fill="white")
    with mj.Renderer(model, width=PANEL[0], height=PANEL[1]) as renderer:
        for observed, target in zip(measured, predicted, strict=True):
            frame = header.copy()
            for panel, joints in enumerate((observed, target)):
                data.qpos[indices] = (joints - offset) / scale
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=options)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_HAZE] = 0
                frame.paste(Image.fromarray(renderer.render()), (panel * PANEL[0], HEADER))
            yield frame


def write_trajectory_pair(path, measured, predicted, calibration, fps, episode, model_label):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive dataset FPS")
    frames = paired_frames(measured, predicted, calibration, episode, model_label)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Install FFmpeg and add it to PATH to create open-loop MP4s.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "trajectory.mp4"
        command = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{SIZE[0]}x{SIZE[1]}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for frame in frames:
                    encoder.stdin.write(frame.tobytes())
            finally:
                frames.close()
                encoder.stdin.close()
                returncode = encoder.wait()
        if returncode:
            raise RuntimeError(f"FFmpeg failed to write {path} (exit {returncode})")
        temporary.replace(path)
