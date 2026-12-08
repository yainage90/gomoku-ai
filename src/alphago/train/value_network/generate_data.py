"""RL Policy 자가 대국으로 Value Network 학습용 데이터셋(.npz)을 생성합니다.

AlphaGo 방식:
    - 초반 `u ~ Uniform(0, max_sl_opening_moves)` 수는 SL 정책(temperature=1.0)으로 다양하게 전개
    - 이후 게임 종료까지 RL 정책(temperature=rl_temperature)으로 대국
    - 결과를 `dataset/processed/*.npz`와 동일한 Ragged Array 포맷으로 저장
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.alphago.features import StateEncoder
from src.alphago.train.rl_policy.self_play import _advance_game_no_legal, _sample_actions
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.common.utils import resolve_amp_dtype, resolve_device, set_seed
from src.env.renju import BLACK, EMPTY, NUM_CELLS, WHITE, RenjuEnv


def _save_selfplay_npz(path: Path, moves_list: list[list[int]], results: list[int]) -> dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_games = len(moves_list)
    offsets = np.zeros(num_games + 1, dtype=np.int64)
    total_moves = sum(len(m) for m in moves_list)
    moves = np.empty(total_moves, dtype=np.uint8)
    results_arr = np.asarray(results, dtype=np.int8)

    cursor = 0
    for i, m in enumerate(moves_list):
        length = len(m)
        moves[cursor : cursor + length] = m
        cursor += length
        offsets[i + 1] = cursor

    np.savez_compressed(path, moves=moves, offsets=offsets, results=results_arr)
    return {
        "num_games": num_games,
        "num_positions": total_moves,
        "black_wins": int(np.sum(results_arr == BLACK)),
        "white_wins": int(np.sum(results_arr == WHITE)),
        "draws": int(np.sum(results_arr == EMPTY)),
    }


def generate_selfplay_dataset(
    rl_checkpoint: Path,
    sl_checkpoint: Path | None,
    output_dir: Path,
    *,
    num_train_games: int = 12000,
    num_val_games: int = 1000,
    batch_games: int = 256,
    max_sl_opening_moves: int = 14,
    sl_temperature: float = 1.0,
    rl_temperature: float = 0.7,
    min_moves: int = 5,
    device_str: str = "auto",
    use_amp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """RL(+초반 SL) 자가 대국 데이터셋을 생성해 `train.npz`와 `val.npz`로 저장합니다."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = resolve_device(device_str)
    amp_dtype = resolve_amp_dtype(device, use_amp)

    rl_model, rl_ckpt = PolicyNetwork.from_checkpoint(rl_checkpoint, map_location=device)
    rl_model.to(device).eval()

    sl_model: PolicyNetwork | None = None
    if sl_checkpoint is not None and sl_checkpoint.exists() and max_sl_opening_moves > 0:
        sl_model, _ = PolicyNetwork.from_checkpoint(sl_checkpoint, map_location=device)
        sl_model.to(device).eval()

    enc_cfg = rl_ckpt.get("encoder_config", {})
    encoder = StateEncoder(
        history_len=int(enc_cfg.get("history_len", 4)),
        include_forbidden=bool(enc_cfg.get("include_forbidden", False)),
    )

    total_target = num_train_games + num_val_games
    all_moves: list[list[int]] = []
    all_results: list[int] = []

    print(
        f"Value용 자가 대국 데이터 생성 시작 | device={device} | target={total_target:,} games "
        f"(train={num_train_games:,}, val={num_val_games:,}) | batch={batch_games}",
        flush=True,
    )
    t0 = time.perf_counter()

    while len(all_moves) < total_target:
        cur_batch = min(batch_games, total_target - len(all_moves))
        envs = [RenjuEnv() for _ in range(cur_batch)]
        sl_cutoffs = (
            rng.integers(0, max_sl_opening_moves + 1, size=cur_batch)
            if sl_model is not None
            else np.zeros(cur_batch, dtype=np.int64)
        )
        active = list(range(cur_batch))

        while active:
            sl_idx: list[int] = []
            rl_idx: list[int] = []
            sl_states: list[np.ndarray] = []
            sl_masks: list[np.ndarray] = []
            rl_states: list[np.ndarray] = []
            rl_masks: list[np.ndarray] = []
            still_active: list[int] = []

            for gi in active:
                env = envs[gi]
                if env.done or len(env.move_history) >= NUM_CELLS:
                    env.done = True
                    continue
                legal_mask = env.get_legal_mask()
                if not np.any(legal_mask):
                    _advance_game_no_legal(env)
                    continue

                state = encoder.encode_env(env)
                still_active.append(gi)
                if sl_model is not None and len(env.move_history) < int(sl_cutoffs[gi]):
                    sl_idx.append(gi)
                    sl_states.append(state)
                    sl_masks.append(legal_mask)
                else:
                    rl_idx.append(gi)
                    rl_states.append(state)
                    rl_masks.append(legal_mask)

            if not still_active:
                break

            if sl_idx and sl_model is not None:
                acts = _sample_actions(
                    sl_model,
                    np.stack(sl_states, axis=0),
                    np.stack(sl_masks, axis=0),
                    device,
                    temperature=sl_temperature,
                    amp_dtype=amp_dtype,
                )
                for k, gi in enumerate(sl_idx):
                    envs[gi].step(int(acts[k]), check_legal=False)

            if rl_idx:
                acts = _sample_actions(
                    rl_model,
                    np.stack(rl_states, axis=0),
                    np.stack(rl_masks, axis=0),
                    device,
                    temperature=rl_temperature,
                    amp_dtype=amp_dtype,
                )
                for k, gi in enumerate(rl_idx):
                    envs[gi].step(int(acts[k]), check_legal=False)

            active = [gi for gi in still_active if not envs[gi].done]

        for env in envs:
            if len(env.move_history) >= min_moves:
                all_moves.append(env.move_history.copy())
                all_results.append(int(env.winner))

        elapsed = time.perf_counter() - t0
        gps = len(all_moves) / max(elapsed, 1e-6)
        print(
            f"  생성 진행: {len(all_moves):,}/{total_target:,} games ({gps:.1f} games/s, {elapsed:.1f}s)",
            flush=True,
        )

    # 셔플 후 train/val 분할 저장
    perm = rng.permutation(len(all_moves))
    shuffled_moves = [all_moves[i] for i in perm]
    shuffled_results = [all_results[i] for i in perm]

    train_stats = _save_selfplay_npz(
        output_dir / "train.npz",
        shuffled_moves[:num_train_games],
        shuffled_results[:num_train_games],
    )
    val_stats = _save_selfplay_npz(
        output_dir / "val.npz",
        shuffled_moves[num_train_games : num_train_games + num_val_games],
        shuffled_results[num_train_games : num_train_games + num_val_games],
    )

    meta = {
        "rl_checkpoint": str(rl_checkpoint),
        "sl_checkpoint": str(sl_checkpoint) if sl_checkpoint is not None else None,
        "max_sl_opening_moves": max_sl_opening_moves,
        "sl_temperature": sl_temperature,
        "rl_temperature": rl_temperature,
        "splits": {"train": train_stats, "val": val_stats},
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Value Network 학습용 RL 자가 대국 데이터 생성")
    parser.add_argument("--rl-checkpoint", type=Path, default=Path("checkpoints/alphago/rl_policy/best.pt"))
    parser.add_argument("--sl-checkpoint", type=Path, default=Path("checkpoints/alphago/sl_policy/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/selfplay"))
    parser.add_argument("--train-games", type=int, default=12000)
    parser.add_argument("--val-games", type=int, default=1000)
    parser.add_argument("--batch-games", type=int, default=256)
    parser.add_argument("--max-sl-opening-moves", type=int, default=14)
    parser.add_argument("--rl-temperature", type=float, default=0.7)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_selfplay_dataset(
        args.rl_checkpoint,
        args.sl_checkpoint,
        args.output_dir,
        num_train_games=args.train_games,
        num_val_games=args.val_games,
        batch_games=args.batch_games,
        max_sl_opening_moves=args.max_sl_opening_moves,
        rl_temperature=args.rl_temperature,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
