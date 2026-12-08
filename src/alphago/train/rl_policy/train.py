"""15x15 렌주 RL(Reinforcement Learning) 정책 네트워크 학습 및 평가 스크립트.

사용 예시:
    # 기본 설정(src/alphago/train/rl_policy/config.yaml)으로 학습
    uv run python -m src.alphago.train.rl_policy.train

    # 커스텀 설정으로 학습
    uv run python -m src.alphago.train.rl_policy.train --config path/to/config.yaml

    # 체크포인트 이어서 학습
    uv run python -m src.alphago.train.rl_policy.train --resume checkpoints/alphago/rl_policy/last.pt

    # 저장된 RL 체크포인트를 SL 정책과 대국 평가
    uv run python -m src.alphago.train.rl_policy.train --eval checkpoints/alphago/rl_policy/best.pt
"""

import argparse
import copy
import json
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.alphago.features import StateEncoder
from src.alphago.train.rl_policy.self_play import evaluate_head_to_head, play_self_play_batch
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.common.lr_schedule import restore_cosine_scheduler
from src.common.tensorboard import TensorBoardLogger, default_tb_log_dir
from src.common.utils import resolve_amp_dtype, resolve_device, set_seed
from src.env.renju import BLACK, WHITE


DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass
class RLTrainConfig:
    sl_checkpoint: Path = Path("checkpoints/alphago/sl_policy/best.pt")
    output_dir: Path = Path("checkpoints/alphago/rl_policy")

    # 자가 대국 및 학습 반복 설정
    iterations: int = 150
    games_per_iter: int = 128
    temperature: float = 1.0
    opponent_temperature: float = 1.0
    mini_batch_size: int = 256

    # 최적화 및 정규화 하이퍼파라미터
    lr: float = 1e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    use_color_baseline: bool = True
    kl_coef: float = 0.005
    entropy_coef: float = 0.001

    # 상대 풀(Opponent Pool) 설정
    pool_add_interval: int = 10
    pool_max_size: int = 20

    # SL 정책 대비 평가 설정
    eval_interval: int = 10
    eval_games: int = 100
    eval_temperature: float = 0.5

    # 실행 설정
    device: str = "auto"
    amp: bool = True
    seed: int = 42
    log_interval: int = 5
    resume: Path | None = None
    resume_lr: float | None = None  # resume 시 이 lr에서 남은 iteration 동안 min_lr까지 다시 감소 (None이면 저장된 lr 이어감)

    @classmethod
    def from_file(cls, path: str | Path) -> "RLTrainConfig":
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {cfg_path}")

        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"설정 파일 최상위는 매핑(dict) 형식이어야 합니다: {cfg_path}")

        valid_fields = {f.name for f in fields(cls)}
        unknown = set(raw) - valid_fields
        if unknown:
            raise ValueError(f"알 수 없는 설정 항목입니다: {sorted(unknown)}")

        for key in ("sl_checkpoint", "output_dir", "resume"):
            if key in raw and raw[key] is not None:
                raw[key] = Path(raw[key])

        return cls(**raw)


def _serialize_config(config: RLTrainConfig) -> dict[str, Any]:
    raw = asdict(config)
    return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


def _clone_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _compute_advantages(
    rewards: np.ndarray,
    colors: np.ndarray,
    *,
    use_color_baseline: bool,
) -> np.ndarray:
    """보상에서 평균(또는 흑/백별 평균)을 빼 분산이 낮은 advantage를 계산합니다."""
    adv = rewards.astype(np.float32).copy()
    if len(adv) == 0:
        return adv

    if use_color_baseline:
        for color in (BLACK, WHITE):
            mask = colors == color
            if np.any(mask):
                adv[mask] -= float(adv[mask].mean())
    else:
        adv -= float(adv.mean())

    return adv


def _set_bn_eval(model: nn.Module) -> None:
    """RL 파인튜닝 시 BatchNorm 러닝 통계가 붕괴되지 않도록 BN 레이어를 eval 모드로 고정합니다."""
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()


def _policy_gradient_step(
    rl_model: PolicyNetwork,
    sl_model: PolicyNetwork | None,
    optimizer: torch.optim.Optimizer,
    *,
    states_np: np.ndarray,
    actions_np: np.ndarray,
    legal_masks_np: np.ndarray,
    advantages_np: np.ndarray,
    mini_batch_size: int,
    kl_coef: float,
    entropy_coef: float,
    grad_clip: float,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler,
) -> dict[str, float]:
    """수집된 궤적 전체에 대해 미니배치 그래디언트 누적으로 REINFORCE 업데이트를 수행합니다."""
    n = len(actions_np)
    if n == 0:
        return {"pg_loss": 0.0, "kl_loss": 0.0, "entropy": 0.0, "total_loss": 0.0}

    rl_model.train()
    _set_bn_eval(rl_model)
    if sl_model is not None:
        sl_model.eval()

    optimizer.zero_grad(set_to_none=True)
    use_autocast = amp_dtype is not None

    total_pg_loss = 0.0
    total_kl_loss = 0.0
    total_entropy = 0.0
    total_loss_val = 0.0

    for start in range(0, n, mini_batch_size):
        end = min(start + mini_batch_size, n)
        mb_size = end - start
        weight = mb_size / n

        states = torch.from_numpy(states_np[start:end]).to(device, non_blocking=True)
        actions = torch.from_numpy(actions_np[start:end]).to(device, non_blocking=True)
        legal_masks = torch.from_numpy(legal_masks_np[start:end]).to(device, non_blocking=True)
        advantages = torch.from_numpy(advantages_np[start:end]).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
            logits = rl_model(states)

        logits_f = logits.float().masked_fill(~legal_masks, float("-inf"))
        log_probs = F.log_softmax(logits_f, dim=-1)
        probs = log_probs.exp()

        chosen_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        pg_loss = -(chosen_log_probs * advantages).mean()

        # 불법수 위치의 0 * (-inf) NaN 방지
        safe_log_probs = torch.where(legal_masks, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_log_probs).sum(dim=-1).mean()

        kl_loss = torch.zeros((), device=device, dtype=torch.float32)
        if sl_model is not None and kl_coef > 0.0:
            with torch.inference_mode():
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                    sl_logits = sl_model(states)
                sl_logits_f = sl_logits.float().masked_fill(~legal_masks, float("-inf"))
                sl_log_probs = F.log_softmax(sl_logits_f, dim=-1)
                safe_sl_log_probs = torch.where(legal_masks, sl_log_probs, torch.zeros_like(sl_log_probs))
            kl_loss = (probs * (safe_log_probs - safe_sl_log_probs)).sum(dim=-1).mean()

        loss = pg_loss + kl_coef * kl_loss - entropy_coef * entropy
        scaled_loss = loss * weight

        if scaler.is_enabled():
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        total_pg_loss += float(pg_loss.item()) * weight
        total_kl_loss += float(kl_loss.item()) * weight
        total_entropy += float(entropy.item()) * weight
        total_loss_val += float(loss.item()) * weight

    if scaler.is_enabled():
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(rl_model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(rl_model.parameters(), grad_clip)
        optimizer.step()

    return {
        "pg_loss": total_pg_loss,
        "kl_loss": total_kl_loss,
        "entropy": total_entropy,
        "total_loss": total_loss_val,
    }


def save_rl_checkpoint(
    path: Path,
    *,
    model: PolicyNetwork,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    iteration: int,
    best_win_rate: float,
    encoder_config: dict[str, Any],
    config: RLTrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "iteration": iteration,
        "best_win_rate": best_win_rate,
        "model_config": model.config,
        "encoder_config": encoder_config,
        "train_config": _serialize_config(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "lr": optimizer.param_groups[0]["lr"],
    }
    torch.save(payload, path)


def train(config: RLTrainConfig) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    amp_dtype = resolve_amp_dtype(device, config.amp)

    if not config.sl_checkpoint.exists():
        raise FileNotFoundError(f"SL 체크포인트를 찾을 수 없습니다: {config.sl_checkpoint}")

    # SL 기준 모델 로드 (평가 및 KL 정규화 기준)
    sl_model, sl_ckpt = PolicyNetwork.from_checkpoint(config.sl_checkpoint, map_location=device)
    sl_model.to(device)
    sl_model.eval()
    for p in sl_model.parameters():
        p.requires_grad_(False)

    encoder_config = dict(sl_ckpt.get("encoder_config", {"history_len": 4, "include_forbidden": False}))
    encoder = StateEncoder(
        history_len=int(encoder_config.get("history_len", 4)),
        include_forbidden=bool(encoder_config.get("include_forbidden", False)),
    )

    # RL 모델: SL 가중치로 초기화
    rl_model = copy.deepcopy(sl_model).to(device)
    for p in rl_model.parameters():
        p.requires_grad_(True)

    opponent_model = copy.deepcopy(sl_model).to(device)
    opponent_model.eval()
    for p in opponent_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        rl_model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(config.iterations, 1),
        eta_min=config.min_lr,
    )
    scaler = torch.amp.GradScaler(
        device=device.type,
        enabled=(amp_dtype == torch.float16),
    )

    # 상대 풀 초기화 (항상 SL 정책 포함)
    opponent_pool: list[dict[str, torch.Tensor]] = [_clone_state_dict_cpu(sl_model)]
    pool_dir = config.output_dir / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)

    start_iter = 1
    best_win_rate = -1.0
    history: list[dict[str, Any]] = []
    history_path = config.output_dir / "history.json"

    if config.resume is not None:
        ckpt = torch.load(config.resume, map_location=device, weights_only=False)
        rl_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iter = int(ckpt["iteration"]) + 1
        scheduler, lr_msg = restore_cosine_scheduler(
            optimizer,
            ckpt["scheduler_state_dict"],
            steps_done=start_iter - 1,
            total_steps=config.iterations,
            min_lr=config.min_lr,
            resume_lr=config.resume_lr,
        )
        best_win_rate = float(ckpt.get("best_win_rate", -1.0))
        if history_path.exists():
            history = [r for r in json.loads(history_path.read_text(encoding="utf-8")) if r["iteration"] < start_iter]
        # 저장된 풀 스냅샷 복원
        saved_pool = sorted(pool_dir.glob("iter_*.pt"))[-config.pool_max_size :]
        for p in saved_pool:
            opponent_pool.append(torch.load(p, map_location="cpu", weights_only=False))
        print(
            f"RL 체크포인트에서 재개합니다: {config.resume} "
            f"(다음 iter: {start_iter}, pool={len(opponent_pool)}, {lr_msg})",
            flush=True,
        )

    num_params = sum(p.numel() for p in rl_model.parameters())
    print(
        f"RL Policy 학습 시작 | device={device} | amp={amp_dtype} | "
        f"params={num_params:,} | iters={config.iterations} | games/iter={config.games_per_iter}",
        flush=True,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = config.output_dir / "best.pt"
    last_path = config.output_dir / "last.pt"
    tb_logger = TensorBoardLogger(default_tb_log_dir(config.output_dir))

    for it in range(start_iter, config.iterations + 1):
        t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        # 상대 풀에서 균등 랜덤 샘플링
        opp_idx = random.randrange(len(opponent_pool))
        opponent_model.load_state_dict(opponent_pool[opp_idx])

        sp_batch = play_self_play_batch(
            rl_model,
            opponent_model,
            encoder,
            num_games=config.games_per_iter,
            device=device,
            temperature=config.temperature,
            opponent_temperature=config.opponent_temperature,
            amp_dtype=amp_dtype,
        )
        t_sp = time.perf_counter() - t0

        advantages = _compute_advantages(
            sp_batch.rewards,
            sp_batch.colors,
            use_color_baseline=config.use_color_baseline,
        )

        t1 = time.perf_counter()
        loss_metrics = _policy_gradient_step(
            rl_model,
            sl_model if config.kl_coef > 0.0 else None,
            optimizer,
            states_np=sp_batch.states,
            actions_np=sp_batch.actions,
            legal_masks_np=sp_batch.legal_masks,
            advantages_np=advantages,
            mini_batch_size=config.mini_batch_size,
            kl_coef=config.kl_coef,
            entropy_coef=config.entropy_coef,
            grad_clip=config.grad_clip,
            device=device,
            amp_dtype=amp_dtype,
            scaler=scaler,
        )
        scheduler.step()
        t_upd = time.perf_counter() - t1

        # 상대 풀에 주기적으로 현재 정책 추가
        if config.pool_add_interval > 0 and it % config.pool_add_interval == 0:
            snap = _clone_state_dict_cpu(rl_model)
            opponent_pool.append(snap)
            torch.save(snap, pool_dir / f"iter_{it:04d}.pt")
            if len(opponent_pool) > config.pool_max_size + 1:
                # 인덱스 0(원본 SL 정책)은 유지하고 가장 오래된 RL 스냅샷 제거
                opponent_pool.pop(1)

        sp_win_rate = (sp_batch.wins + 0.5 * sp_batch.draws) / max(sp_batch.num_games, 1)

        record: dict[str, Any] = {
            "iteration": it,
            "lr": current_lr,
            "opponent_idx": opp_idx,
            "pool_size": len(opponent_pool),
            "self_play": {
                "games": sp_batch.num_games,
                "wins": sp_batch.wins,
                "losses": sp_batch.losses,
                "draws": sp_batch.draws,
                "win_rate": sp_win_rate,
                "avg_moves": sp_batch.avg_moves,
                "positions": len(sp_batch.actions),
                "elapsed_sec": t_sp,
            },
            "train": {
                **loss_metrics,
                "elapsed_sec": t_upd,
            },
            "eval_vs_sl": None,
            "is_best": False,
        }

        # 주기적 SL 대비 평가
        should_eval = (
            config.eval_interval > 0
            and (it % config.eval_interval == 0 or it == config.iterations)
        )
        if should_eval:
            t_ev0 = time.perf_counter()
            eval_res = evaluate_head_to_head(
                rl_model,
                sl_model,
                encoder,
                num_games=config.eval_games,
                device=device,
                temperature=config.eval_temperature,
                amp_dtype=amp_dtype,
            )
            t_ev = time.perf_counter() - t_ev0
            is_best = eval_res.win_rate > best_win_rate
            if is_best:
                best_win_rate = eval_res.win_rate
                save_rl_checkpoint(
                    best_path,
                    model=rl_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    iteration=it,
                    best_win_rate=best_win_rate,
                    encoder_config=encoder_config,
                    config=config,
                )

            record["eval_vs_sl"] = {
                "games": eval_res.num_games,
                "wins": eval_res.wins,
                "losses": eval_res.losses,
                "draws": eval_res.draws,
                "win_rate": eval_res.win_rate,
                "black_win_rate": eval_res.black_wins / max(eval_res.black_games, 1),
                "white_win_rate": eval_res.white_wins / max(eval_res.white_games, 1),
                "avg_moves": eval_res.avg_moves,
                "elapsed_sec": t_ev,
            }
            record["is_best"] = is_best

            marker = " *best*" if is_best else ""
            print(
                f"[Eval iter {it:03d}/{config.iterations:03d}] vs SL: "
                f"WR={100.0 * eval_res.win_rate:5.1f}% "
                f"(W={eval_res.wins}/L={eval_res.losses}/D={eval_res.draws}, "
                f"B={eval_res.black_wins}/{eval_res.black_games}, "
                f"W={eval_res.white_wins}/{eval_res.white_games}, "
                f"avg_moves={eval_res.avg_moves:.1f}, {t_ev:.1f}s){marker}",
                flush=True,
            )

        save_rl_checkpoint(
            last_path,
            model=rl_model,
            optimizer=optimizer,
            scheduler=scheduler,
            iteration=it,
            best_win_rate=best_win_rate,
            encoder_config=encoder_config,
            config=config,
        )

        history.append(record)
        tb_logger.log_record(record)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if config.log_interval > 0 and (it % config.log_interval == 0 or it == 1 or it == config.iterations):
            print(
                f"[Iter {it:03d}/{config.iterations:03d}] lr={current_lr:.2e} | "
                f"sp_wr={100.0 * sp_win_rate:5.1f}% (avg_m={sp_batch.avg_moves:.1f}, pos={len(sp_batch.actions):,}) | "
                f"pg={loss_metrics['pg_loss']:+.4f} kl={loss_metrics['kl_loss']:.4f} ent={loss_metrics['entropy']:.3f} | "
                f"sp={t_sp:.1f}s upd={t_upd:.1f}s",
                flush=True,
            )

    tb_logger.close()

    if not best_path.exists():
        save_rl_checkpoint(
            best_path,
            model=rl_model,
            optimizer=optimizer,
            scheduler=scheduler,
            iteration=config.iterations,
            best_win_rate=best_win_rate,
            encoder_config=encoder_config,
            config=config,
        )

    return {
        "best_win_rate_vs_sl": best_win_rate,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": history,
    }


def evaluate_rl_checkpoint(
    rl_checkpoint: Path,
    sl_checkpoint: Path,
    *,
    num_games: int = 100,
    temperature: float = 0.5,
    device_str: str = "auto",
    use_amp: bool = True,
) -> dict[str, Any]:
    device = resolve_device(device_str)
    amp_dtype = resolve_amp_dtype(device, use_amp)

    rl_model, rl_ckpt = PolicyNetwork.from_checkpoint(rl_checkpoint, map_location=device)
    sl_model, _ = PolicyNetwork.from_checkpoint(sl_checkpoint, map_location=device)
    rl_model.to(device).eval()
    sl_model.to(device).eval()

    enc_cfg = rl_ckpt.get("encoder_config", {})
    encoder = StateEncoder(
        history_len=int(enc_cfg.get("history_len", 4)),
        include_forbidden=bool(enc_cfg.get("include_forbidden", False)),
    )

    res = evaluate_head_to_head(
        rl_model,
        sl_model,
        encoder,
        num_games=num_games,
        device=device,
        temperature=temperature,
        amp_dtype=amp_dtype,
    )
    print(
        f"[Eval {rl_checkpoint.name} vs {sl_checkpoint.name}] "
        f"WR={100.0 * res.win_rate:5.1f}% "
        f"(W={res.wins}/L={res.losses}/D={res.draws}, avg_moves={res.avg_moves:.1f})",
        flush=True,
    )
    return asdict(res) | {"win_rate": res.win_rate}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="15x15 렌주 RL 정책 네트워크 학습 스크립트")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="학습 설정 파일 경로 (.yaml)")
    parser.add_argument("--resume", type=Path, default=None, help="이어서 학습할 RL 체크포인트 경로")
    parser.add_argument(
        "--resume-lr",
        type=float,
        default=None,
        help="resume 시 시작 lr (남은 iteration 동안 min_lr까지 Cosine 감소). 생략하면 저장된 lr을 이어감",
    )
    parser.add_argument(
        "--eval",
        dest="eval_checkpoint",
        type=Path,
        default=None,
        help="학습 없이 지정한 RL 체크포인트를 SL 정책과 대국 평가",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RLTrainConfig.from_file(args.config)

    if args.eval_checkpoint is not None:
        evaluate_rl_checkpoint(
            args.eval_checkpoint,
            config.sl_checkpoint,
            num_games=config.eval_games,
            temperature=config.eval_temperature,
            device_str=config.device,
            use_amp=config.amp,
        )
        return

    if args.resume is not None:
        config.resume = args.resume
    if args.resume_lr is not None:
        config.resume_lr = args.resume_lr

    train(config)


if __name__ == "__main__":
    main()
