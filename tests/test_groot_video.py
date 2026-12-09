from types import SimpleNamespace

import numpy as np
import pytest

from lerobot_wandb.cli import build_parser
from lerobot_wandb.groot.video import _joints, _predict


def test_groot_help_describes_the_side_by_side_preview(capsys):
    assert "held-out SO-101" in build_parser().format_help()

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["groot", "--help"])
    assert exc.value.code == 0
    assert "side-by-side MP4" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["groot", "video", "--help"])
    assert exc.value.code == 0
    assert "native GR00T environment" in capsys.readouterr().out


def test_preview_arguments():
    args = build_parser().parse_args(
        [
            "groot",
            "video",
            "--config",
            "holdout.json",
            "--checkpoint",
            "checkpoint-500",
            "--groot-python",
            "/groot/bin/python",
            "--output",
            "preview.mp4",
            "--step",
            "500",
        ]
    )
    assert args.step == 500
    assert args.groot_python == "/groot/bin/python"


def test_replay_uses_each_decoded_target_once_and_trims_last_chunk():
    starts = []
    config = {"action": SimpleNamespace(delta_indices=[0, 1, 2]), "video": SimpleNamespace(delta_indices=[0])}

    def chunk(start):
        starts.append(start)
        arm = np.tile(np.arange(start, start + 3)[:, None], (1, 5))
        return _joints(arm, -arm[:, :1])

    predicted = _predict(config, np.zeros((8, 6)), chunk)
    assert starts == [0, 3, 6]
    np.testing.assert_array_equal(predicted[:, 0], np.arange(8))
    np.testing.assert_array_equal(predicted[:, 5], -np.arange(8))


@pytest.mark.parametrize(("action", "video"), [([0, 2], [0]), ([0, 1], [1])])
def test_rejects_misaligned_timesteps(action, video):
    config = {"action": SimpleNamespace(delta_indices=action), "video": SimpleNamespace(delta_indices=video)}
    with pytest.raises(ValueError):
        _predict(config, np.zeros((1, 6)), None)


def test_callback_schedules_requested_steps_and_keeps_existing_saves(tmp_path):
    pytest.importorskip("transformers")
    from lerobot_wandb.groot.callback import HoldoutVideoCallback

    cfg = tmp_path / "holdout.json"
    cfg.touch()
    cb = HoldoutVideoCallback(cfg, every_steps=3)
    for step, original_save, expected_save in [(1, False, False), (2, True, True), (3, False, True)]:
        state = SimpleNamespace(global_step=step, is_world_process_zero=True)
        control = SimpleNamespace(should_save=original_save)
        assert cb.on_step_end(None, state, control).should_save is expected_save
        if step != 3:
            assert cb.on_save(None, state, control) is None
    state = SimpleNamespace(global_step=3, is_world_process_zero=False)
    assert cb.on_save(None, state, control) is None
    with pytest.raises(ValueError):
        HoldoutVideoCallback(cfg, every_steps=0)
