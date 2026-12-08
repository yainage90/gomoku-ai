"""TensorBoard 로깅 및 history.json 동기화 테스트."""

from __future__ import annotations

import json
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.common.tensorboard import (
    TensorBoardLogger,
    default_tb_log_dir,
    extract_step,
    record_to_scalars,
    sync_all_histories,
)


def test_extract_step() -> None:
    assert extract_step({"iteration": 12}) == 12
    assert extract_step({"epoch": 3}) == 3
    assert extract_step({"step": 99}) == 99
    assert extract_step({"lr": 1e-3}) is None


def test_record_to_scalars_alphago_zero() -> None:
    record = {
        "iteration": 549,
        "lr": 1.4e-4,
        "total_games": 35136,
        "self_play": {
            "games": 64,
            "black_wins": 48,
            "white_wins": 12,
            "draws": 4,
            "positions": 1280,
            "avg_moves": 20.0,
            "elapsed_sec": 64.0,
        },
        "train": {
            "total_loss": 2.5,
            "policy_loss": 2.2,
            "value_loss": 0.3,
        },
        "arena": {
            "win_rate": 0.75,
            "promoted": True,
            "pair_scores": [2.0, 1.0],
            "black": {"wins": 5, "losses": 5, "draws": 0},
            "white": {"wins": 10, "losses": 0, "draws": 0},
            "tactical": {
                "accuracy": 0.75,
                "cases": {"immediate_win": True, "black_four_three": False},
            },
        },
    }
    scalars = record_to_scalars(record)

    assert "iteration" not in scalars
    assert scalars["train/lr"] == 1.4e-4
    assert scalars["meta/total_games"] == 35136.0
    assert scalars["self_play/black_win_rate"] == 0.75
    assert scalars["self_play/white_win_rate"] == 0.1875
    assert scalars["self_play/draw_rate"] == 0.0625
    assert scalars["self_play/games_per_sec"] == 1.0
    assert scalars["self_play/positions_per_sec"] == 20.0
    assert scalars["arena/promoted"] == 1.0
    assert scalars["arena/black_win_rate"] == 0.5
    assert scalars["arena/white_win_rate"] == 1.0
    assert scalars["arena/tactical/cases/immediate_win"] == 1.0
    assert scalars["arena/tactical/cases/black_four_three"] == 0.0
    assert "arena/pair_scores" not in scalars


def test_default_tb_log_dir() -> None:
    assert default_tb_log_dir(Path("checkpoints/alphago_zero")) == Path("runs/alphago_zero")
    assert default_tb_log_dir(Path("checkpoints/alphago/sl_policy")) == Path("runs/alphago/sl_policy")
    assert default_tb_log_dir(Path("/tmp/custom_out")) == Path("/tmp/custom_out/tensorboard")


def test_sync_all_histories_and_event_accumulator(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    runs_dir = tmp_path / "runs"
    (ckpt_dir / "alphago_zero").mkdir(parents=True)
    (ckpt_dir / "alphago" / "sl_policy").mkdir(parents=True)

    (ckpt_dir / "alphago_zero" / "history.json").write_text(
        json.dumps(
            [
                {"iteration": 1, "lr": 1e-3, "train": {"total_loss": 5.0}},
                {"iteration": 2, "lr": 9e-4, "train": {"total_loss": 4.5}},
            ]
        ),
        encoding="utf-8",
    )
    (ckpt_dir / "alphago" / "sl_policy" / "history.json").write_text(
        json.dumps(
            [
                {"epoch": 1, "lr": 1e-3, "val": {"loss": 1.6, "top1_acc": 0.51}, "is_best": True},
            ]
        ),
        encoding="utf-8",
    )

    counts = sync_all_histories(ckpt_dir, runs_dir, overwrite=True)
    assert counts == {"alphago/sl_policy": 1, "alphago_zero": 2}

    acc = EventAccumulator(str(runs_dir / "alphago_zero"))
    acc.Reload()
    tags = set(acc.Tags()["scalars"])
    assert {"train/lr", "train/total_loss"}.issubset(tags)
    events = acc.Scalars("train/total_loss")
    assert [(e.step, round(e.value, 2)) for e in events] == [(1, 5.0), (2, 4.5)]


def test_tensorboard_logger_disabled_is_noop(tmp_path: Path) -> None:
    log_dir = tmp_path / "disabled_tb"
    with TensorBoardLogger(log_dir, enabled=False) as logger:
        assert not logger.active
        assert logger.log_record({"iteration": 1, "lr": 1e-3}) == 0
    assert not log_dir.exists()
