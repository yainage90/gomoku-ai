"""TensorBoard 지표 로깅 및 history.json 동기화 유틸리티.

사용 예시:
    # 기존 checkpoints/**/history.json을 runs/로 일괄 변환
    uv run python -m src.common.tensorboard

    # 학습 중인 history.json을 주기적으로 감시하며 실시간 반영
    uv run python -m src.common.tensorboard --watch --interval 15

    # TensorBoard 실행
    uv run tensorboard --logdir runs --port 6006
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any


def extract_step(record: dict[str, Any]) -> int | None:
    """히스토리 레코드에서 X축 스텝(iteration 또는 epoch)을 추출한다."""
    for key in ("iteration", "epoch", "step"):
        val = record.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _flatten_scalars(
    obj: dict[str, Any],
    prefix: str,
    out: dict[str, float],
) -> None:
    for key, val in obj.items():
        if val is None:
            continue
        tag = f"{prefix}/{key}" if prefix else key
        if isinstance(val, dict):
            _flatten_scalars(val, tag, out)
        elif isinstance(val, bool):
            out[tag] = 1.0 if val else 0.0
        elif isinstance(val, (int, float)):
            fval = float(val)
            if math.isfinite(fval):
                out[tag] = fval


def record_to_scalars(record: dict[str, Any]) -> dict[str, float]:
    """단일 학습 히스토리 레코드를 TensorBoard 스칼라 딕셔너리로 변환한다."""
    scalars: dict[str, float] = {}

    for key, val in record.items():
        if key in ("iteration", "epoch", "step") or val is None:
            continue
        if isinstance(val, dict):
            _flatten_scalars(val, key, scalars)
        elif isinstance(val, bool):
            scalars[f"meta/{key}"] = 1.0 if val else 0.0
        elif isinstance(val, (int, float)):
            fval = float(val)
            if math.isfinite(fval):
                tag = "train/lr" if key == "lr" else f"meta/{key}"
                scalars[tag] = fval

    # 파생 지표: self_play 승률 및 처리 속도
    sp = record.get("self_play")
    if isinstance(sp, dict):
        games = sp.get("games")
        if isinstance(games, (int, float)) and games > 0:
            if isinstance(sp.get("black_wins"), (int, float)):
                scalars["self_play/black_win_rate"] = float(sp["black_wins"]) / float(games)
            if isinstance(sp.get("white_wins"), (int, float)):
                scalars["self_play/white_win_rate"] = float(sp["white_wins"]) / float(games)
            if isinstance(sp.get("draws"), (int, float)):
                scalars["self_play/draw_rate"] = float(sp["draws"]) / float(games)
        elapsed = sp.get("elapsed_sec")
        if isinstance(elapsed, (int, float)) and elapsed > 0:
            if isinstance(games, (int, float)) and games > 0:
                scalars["self_play/games_per_sec"] = float(games) / float(elapsed)
            positions = sp.get("positions")
            if isinstance(positions, (int, float)) and positions > 0:
                scalars["self_play/positions_per_sec"] = float(positions) / float(elapsed)

    # 파생 지표: arena 흑/백 승률
    arena = record.get("arena")
    if isinstance(arena, dict):
        for color in ("black", "white"):
            side = arena.get(color)
            if isinstance(side, dict):
                w = side.get("wins", 0)
                l = side.get("losses", 0)
                d = side.get("draws", 0)
                total = w + l + d
                if total > 0:
                    scalars[f"arena/{color}_win_rate"] = (float(w) + 0.5 * float(d)) / float(total)

    return scalars


class TensorBoardLogger:
    """torch.utils.tensorboard.SummaryWriter 경량 래퍼.

    tensorboard 패키지가 설치되지 않은 환경에서는 no-op으로 안전하게 동작한다.
    """

    def __init__(self, log_dir: str | Path, enabled: bool = True) -> None:
        self.log_dir = Path(log_dir)
        self._writer: Any = None
        if not enabled:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(self.log_dir))

    @property
    def active(self) -> bool:
        return self._writer is not None

    def log_record(self, record: dict[str, Any], step: int | None = None) -> int:
        """레코드의 모든 스칼라를 TensorBoard에 기록하고 기록된 항목 수를 반환한다."""
        if self._writer is None:
            return 0
        resolved_step = step if step is not None else extract_step(record)
        if resolved_step is None:
            return 0
        scalars = record_to_scalars(record)
        for tag, value in scalars.items():
            self._writer.add_scalar(tag, value, global_step=resolved_step)
        self._writer.flush()
        return len(scalars)

    def log_history(
        self,
        history: list[dict[str, Any]],
        after_step: int | None = None,
    ) -> int:
        """히스토리 목록에서 after_step 이후의 레코드들을 기록하고 기록된 레코드 수를 반환한다."""
        if self._writer is None:
            return 0
        count = 0
        for record in history:
            if not isinstance(record, dict):
                continue
            step = extract_step(record)
            if step is None:
                continue
            if after_step is not None and step <= after_step:
                continue
            scalars = record_to_scalars(record)
            for tag, value in scalars.items():
                self._writer.add_scalar(tag, value, global_step=step)
            count += 1
        if count > 0:
            self._writer.flush()
        return count

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self) -> "TensorBoardLogger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def default_tb_log_dir(output_dir: str | Path, runs_dir: str | Path = Path("runs")) -> Path:
    """체크포인트 출력 디렉토리에 대응하는 TensorBoard 로그 디렉토리를 계산한다.

    예: checkpoints/alphago_zero -> runs/alphago_zero
        checkpoints/alphago/sl_policy -> runs/alphago/sl_policy
    """
    out = Path(output_dir)
    runs = Path(runs_dir)
    parts = out.parts
    if "checkpoints" in parts:
        idx = parts.index("checkpoints")
        rel = Path(*parts[idx + 1 :]) if idx + 1 < len(parts) else Path(out.name)
        return runs / rel
    return out / "tensorboard"


def _clear_event_files(log_dir: Path) -> None:
    if not log_dir.exists():
        return
    for event_file in log_dir.glob("events.out.tfevents.*"):
        event_file.unlink(missing_ok=True)


def _read_history(history_path: Path) -> list[dict[str, Any]]:
    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return raw if isinstance(raw, list) else []


def sync_history_file(
    history_path: Path,
    log_dir: Path,
    *,
    overwrite: bool = True,
) -> int:
    """단일 history.json 파일을 TensorBoard 이벤트 파일로 변환한다."""
    history = _read_history(history_path)
    if overwrite:
        _clear_event_files(log_dir)
    with TensorBoardLogger(log_dir) as logger:
        return logger.log_history(history)


def discover_history_files(checkpoints_dir: Path = Path("checkpoints")) -> list[Path]:
    if not checkpoints_dir.exists():
        return []
    return sorted(checkpoints_dir.rglob("history.json"))


def sync_all_histories(
    checkpoints_dir: Path = Path("checkpoints"),
    runs_dir: Path = Path("runs"),
    *,
    overwrite: bool = True,
) -> dict[str, int]:
    """checkpoints 디렉토리 아래의 모든 history.json을 runs 디렉토리로 변환한다."""
    results: dict[str, int] = {}
    for history_path in discover_history_files(checkpoints_dir):
        rel_dir = history_path.parent.relative_to(checkpoints_dir)
        log_dir = runs_dir / rel_dir
        count = sync_history_file(history_path, log_dir, overwrite=overwrite)
        results[str(rel_dir)] = count
    return results


def watch_histories(
    checkpoints_dir: Path = Path("checkpoints"),
    runs_dir: Path = Path("runs"),
    interval: float = 10.0,
) -> None:
    """history.json 파일들의 변경을 감시하며 새로운 스텝을 실시간으로 TensorBoard에 추가한다."""
    writers: dict[Path, TensorBoardLogger] = {}
    last_steps: dict[Path, int] = {}

    try:
        while True:
            for history_path in discover_history_files(checkpoints_dir):
                rel_dir = history_path.parent.relative_to(checkpoints_dir)
                log_dir = runs_dir / rel_dir
                history = _read_history(history_path)
                if not history:
                    continue

                if history_path not in writers:
                    _clear_event_files(log_dir)
                    writers[history_path] = TensorBoardLogger(log_dir)
                    last_steps[history_path] = -1

                prev_step = last_steps[history_path]
                logged = writers[history_path].log_history(history, after_step=prev_step)
                if logged > 0:
                    steps = [s for r in history if (s := extract_step(r)) is not None]
                    if steps:
                        last_steps[history_path] = max(steps)
                    print(
                        f"[TensorBoard sync] {rel_dir}: +{logged} step(s) "
                        f"(latest={last_steps[history_path]})",
                        flush=True,
                    )
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        for writer in writers.values():
            writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="checkpoints/**/history.json을 TensorBoard 이벤트 파일로 변환합니다."
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path("checkpoints"),
        help="history.json을 탐색할 체크포인트 루트 디렉토리 (기본값: checkpoints)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="TensorBoard 이벤트 파일을 저장할 디렉토리 (기본값: runs)",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="history.json 변경을 주기적으로 감시하여 새 스텝을 실시간 반영",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=10.0,
        help="--watch 모드 폴링 주기(초) (기본값: 10.0)",
    )
    args = parser.parse_args()

    if args.watch:
        print(
            f"Watching {args.checkpoints_dir}/**/history.json -> {args.runs_dir}/ "
            f"(interval={args.interval}s)",
            flush=True,
        )
        watch_histories(args.checkpoints_dir, args.runs_dir, interval=args.interval)
        return

    results = sync_all_histories(args.checkpoints_dir, args.runs_dir, overwrite=True)
    if not results:
        print(f"변환할 history.json을 찾지 못했습니다: {args.checkpoints_dir}")
        return
    for run_name, count in results.items():
        print(f"  {run_name}: {count} steps -> {args.runs_dir / run_name}")
    print(f"완료! 실행 명령: uv run tensorboard --logdir {args.runs_dir} --port 6006")


if __name__ == "__main__":
    main()
