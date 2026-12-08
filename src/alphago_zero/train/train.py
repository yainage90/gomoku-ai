"""15x15 렌주 AlphaGo Zero 학습 및 평가 스크립트.

사용 예시:
    # 기본 설정(src/alphago_zero/train/config.yaml)으로 학습
    uv run python -m src.alphago_zero.train.train

    # 커스텀 설정으로 학습
    uv run python -m src.alphago_zero.train.train --config path/to/config.yaml

    # 체크포인트(+ 리플레이 버퍼)에서 이어서 학습
    uv run python -m src.alphago_zero.train.train --resume checkpoints/alphago_zero/last.pt

    # 기보 SL로 초기화한 가중치에서 새 run 시작 (옵티마이저/버퍼/회차는 새로 시작)
    uv run python -m src.alphago_zero.train.train --init-from checkpoints/alphago_zero_sl/best.pt \
        --output-dir checkpoints/alphago_zero_slinit

    # 저장된 체크포인트를 다른 Zero 모델 또는 AlphaGo 1 정책 모델과 평가
    uv run python -m src.alphago_zero.train.train --eval checkpoints/alphago_zero/best.pt --opponent checkpoints/alphago/rl_policy/best.pt
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.alphago_zero.features import ZeroStateEncoder
from src.alphago_zero.mcts.evaluator import DualHeadEvaluator
from src.alphago_zero.model import DualHeadResNet
from src.alphago_zero.train.arena import (
    ArenaResult,
    evaluate_models_batched,
    evaluate_tactical_suite,
    evaluate_vs_alphago_policy,
)
from src.alphago_zero.train.replay_buffer import ReplayBuffer
from src.alphago_zero.train.parallel_self_play import ParallelSelfPlay
from src.alphago_zero.train.self_play import SelfPlayPool
from src.common.tensorboard import TensorBoardLogger, default_tb_log_dir
from src.common.utils import resolve_amp_dtype, resolve_device, set_seed

DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass
class ZeroTrainConfig:
    output_dir: Path = Path("checkpoints/alphago_zero")

    # 상태 인코더 & 모델
    history_mode: str = "compact"
    history_steps: int = 8
    include_forbidden: bool = False
    channels: int = 128
    num_blocks: int = 10
    policy_head_channels: int = 2
    value_head_channels: int = 1
    value_hidden_dim: int = 256

    # 자가 대국 (Self-Play)
    iterations: int = 200
    games_per_iter: int = 64
    self_play_batch_games: int = 64
    self_play_workers: int = 0          # 0: 메인 프로세스에서 자가 대국, N>=1: 상주 워커 N개로 병렬 수행
    self_play_worker_batch: int = 32    # 워커 1개가 동시에 진행하는 게임 수 (self_play_workers>=1일 때)
    self_play_sims: int = 200
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.15
    dirichlet_epsilon: float = 0.25
    temp_threshold: int = 24
    random_opening_prob: float = 0.0
    resign_threshold: float | None = None
    resign_consecutive_moves: int = 3
    resign_disable_prob: float = 0.1
    limited_tactics_prob: float = 0.0   # 이 확률로 VCF/VCT 필승 탐색을 끈 자가 대국 판을 섞음

    # 리플레이 버퍼 & 최적화
    buffer_size: int = 200_000
    min_buffer_size: int = 2048
    augment: bool = True
    train_steps_per_iter: int = 200
    batch_size: int = 256
    optimizer: str = "adamw"
    lr: float = 1e-3
    min_lr: float = 1e-4               # lr_schedule=cosine일 때 하한
    lr_schedule: str = "cosine"        # cosine | step (AlphaGo Zero 논문: 단계적 감소)
    lr_milestones: list[int] = field(default_factory=list)  # step: 이 회차부터 lr *= lr_gamma (절대 회차)
    lr_gamma: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    value_loss_weight: float = 1.0

    # 아레나 게이트키핑
    eval_interval: int = 5
    eval_games: int = 40
    eval_batch_games: int = 40
    eval_sims: int = 200
    eval_temp_moves: int = 4
    eval_temperature: float = 0.5
    promote_threshold: float = 0.55
    reset_candidate_on_reject: bool = False

    # 실행 설정
    device: str = "auto"
    amp: bool = True
    seed: int = 42
    save_buffer_interval: int = 1
    resume: Path | None = None
    init_from: Path | None = None

    @classmethod
    def from_file(cls, path: str | Path) -> "ZeroTrainConfig":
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
        for key in ("output_dir", "resume", "init_from"):
            if key in raw and raw[key] is not None:
                raw[key] = Path(raw[key])
        return cls(**raw)

    def __post_init__(self) -> None:
        if self.lr_schedule not in ("cosine", "step"):
            raise ValueError(f"lr_schedule은 cosine 또는 step이어야 합니다: {self.lr_schedule!r}")
        self.lr_milestones = sorted(int(m) for m in self.lr_milestones)


def _step_schedule_lr(config: ZeroTrainConfig, iteration: int) -> float:
    """step 스케줄에서 `iteration` 회차의 학습률: lr * gamma^(지난 milestone 수)."""
    passed = sum(1 for m in config.lr_milestones if iteration >= m)
    return float(config.lr) * (float(config.lr_gamma) ** passed)


def _serialize_config(config: ZeroTrainConfig) -> dict[str, Any]:
    raw = asdict(config)
    return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


def _clone_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _capture_rng_state(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "numpy_bit_generator": rng.bit_generator.state,
        "python_random": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(
    rng: np.random.Generator,
    rng_state: dict[str, Any] | None,
    *,
    fallback_seed: int,
    start_iter: int,
) -> np.random.Generator:
    if not rng_state:
        # 구버전 체크포인트 재개 시 동일 자가대국 시드 반복 방지
        return np.random.default_rng([int(fallback_seed), int(start_iter)])

    if "numpy_bit_generator" in rng_state:
        rng.bit_generator.state = rng_state["numpy_bit_generator"]
    if "python_random" in rng_state:
        random.setstate(rng_state["python_random"])
    if "torch_cpu" in rng_state and rng_state["torch_cpu"] is not None:
        torch.set_rng_state(torch.as_tensor(rng_state["torch_cpu"], dtype=torch.uint8).cpu())
    if (
        torch.cuda.is_available()
        and rng_state.get("torch_cuda") is not None
        and len(rng_state["torch_cuda"]) == torch.cuda.device_count()
    ):
        torch.cuda.set_rng_state_all(
            [torch.as_tensor(s, dtype=torch.uint8).cpu() for s in rng_state["torch_cuda"]]
        )
    return rng


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _build_optimizer(model: nn.Module, config: ZeroTrainConfig) -> torch.optim.Optimizer:
    opt_name = config.optimizer.lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    if opt_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"지원하지 않는 optimizer입니다: {config.optimizer!r} (adamw 또는 sgd)")


def _train_steps(
    model: DualHeadResNet,
    buffer: ReplayBuffer,
    optimizer: torch.optim.Optimizer,
    *,
    num_steps: int,
    batch_size: int,
    augment: bool,
    grad_clip: float,
    value_loss_weight: float = 1.0,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler,
    rng: np.random.Generator,
) -> dict[str, float]:
    """리플레이 버퍼에서 미니배치를 샘플링해 결합 손실(MSE + Cross-Entropy)로 `num_steps`회 학습합니다."""
    model.train()
    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    entropy_sum = 0.0
    sign_correct = 0
    sign_total = 0
    decisive_v_sq_sum = 0.0
    draw_abs_sum = 0.0
    draw_total = 0

    for _ in range(num_steps):
        states_np, pis_np, zs_np = buffer.sample_batch(batch_size, rng, augment=augment)
        states_t = torch.from_numpy(states_np).to(device, non_blocking=False)
        pis_t = torch.from_numpy(pis_np).to(device, non_blocking=False)
        zs_t = torch.from_numpy(zs_np).to(device, non_blocking=False)

        optimizer.zero_grad(set_to_none=True)
        autocast_ctx = (
            torch.autocast(device_type=device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with autocast_ctx:
            policy_logits, pred_values = model(states_t)
            log_probs = F.log_softmax(policy_logits.float(), dim=-1)
            policy_loss = -(pis_t * log_probs).sum(dim=-1).mean()
            value_loss = F.mse_loss(pred_values.float(), zs_t)
            loss = value_loss_weight * value_loss + policy_loss

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        with torch.no_grad():
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(dim=-1).mean().item()
            pred_f = pred_values.float()
            nonzero = zs_t != 0
            if bool(nonzero.any()):
                sign_correct += int(((pred_f[nonzero] > 0) == (zs_t[nonzero] > 0)).sum().item())
                sign_total += int(nonzero.sum().item())
                decisive_v_sq_sum += float(((pred_f[nonzero] - zs_t[nonzero]) ** 2).sum().item())
            draw_mask = ~nonzero
            if bool(draw_mask.any()):
                draw_abs_sum += float(pred_f[draw_mask].abs().sum().item())
                draw_total += int(draw_mask.sum().item())

        total_loss_sum += float(loss.item())
        policy_loss_sum += float(policy_loss.item())
        value_loss_sum += float(value_loss.item())
        entropy_sum += float(entropy)

    model.eval()
    denom = max(1, num_steps)
    total_samples = sign_total + draw_total
    return {
        "total_loss": total_loss_sum / denom,
        "policy_loss": policy_loss_sum / denom,
        "value_loss": value_loss_sum / denom,
        "decisive_value_loss": (decisive_v_sq_sum / sign_total) if sign_total > 0 else 0.0,
        "draw_mean_abs_pred": (draw_abs_sum / draw_total) if draw_total > 0 else 0.0,
        "draw_pos_ratio": (draw_total / total_samples) if total_samples > 0 else 0.0,
        "entropy": entropy_sum / denom,
        "value_sign_acc": (sign_correct / sign_total) if sign_total > 0 else 0.0,
    }


def _save_model_checkpoint(
    path: Path,
    model: DualHeadResNet,
    encoder: ZeroStateEncoder,
    config: ZeroTrainConfig,
    *,
    iteration: int,
    total_games: int,
    total_positions: int,
    total_steps: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iteration": iteration,
            "total_games": total_games,
            "total_positions": total_positions,
            "total_steps": total_steps,
            "model_config": model.config,
            "encoder_config": encoder.config,
            "train_config": _serialize_config(config),
            "model_state_dict": _clone_state_dict_cpu(model),
        },
        path,
    )


def _load_init_weights(
    path: Path,
    model: DualHeadResNet,
    encoder: ZeroStateEncoder,
    log: Any,
) -> None:
    """SL 초기화 체크포인트에서 모델 가중치만 불러옵니다. 구조/인코더가 다르면 오류."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ckpt_model_cfg = {k: int(v) for k, v in ckpt["model_config"].items()}
    if ckpt_model_cfg != {k: int(v) for k, v in model.config.items()}:
        raise ValueError(f"모델 구조 불일치: init={ckpt_model_cfg} vs 현재={model.config}")
    ckpt_enc = ZeroStateEncoder.from_config(ckpt.get("encoder_config")).config
    if ckpt_enc != encoder.config:
        raise ValueError(f"인코더 설정 불일치: init={ckpt_enc} vs 현재={encoder.config}")
    model.load_state_dict(ckpt["model_state_dict"])
    log(f"초기 가중치 로드: {path} (sl_init={bool(ckpt.get('sl_init', False))})")


def train(config: ZeroTrainConfig) -> dict[str, Any]:
    """AlphaGo Zero 메인 반복 학습 루프 (Self-Play -> Train -> Arena Gatekeeping)."""
    set_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = resolve_device(config.device)
    amp_dtype = resolve_amp_dtype(device, config.amp)

    output_dir = config.output_dir
    pool_dir = output_dir / "pool"
    output_dir.mkdir(parents=True, exist_ok=True)
    pool_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    encoder = ZeroStateEncoder(
        history_mode=config.history_mode,  # type: ignore[arg-type]
        history_steps=config.history_steps,
        include_forbidden=config.include_forbidden,
    )
    candidate_model = DualHeadResNet(
        in_channels=encoder.num_channels,
        channels=config.channels,
        num_blocks=config.num_blocks,
        policy_head_channels=config.policy_head_channels,
        value_head_channels=config.value_head_channels,
        value_hidden_dim=config.value_hidden_dim,
    ).to(device)
    best_model = DualHeadResNet(
        in_channels=encoder.num_channels,
        channels=config.channels,
        num_blocks=config.num_blocks,
        policy_head_channels=config.policy_head_channels,
        value_head_channels=config.value_head_channels,
        value_hidden_dim=config.value_hidden_dim,
    ).to(device)
    best_model.load_state_dict(candidate_model.state_dict())

    optimizer = _build_optimizer(candidate_model, config)
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
    if config.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.iterations),
            eta_min=config.min_lr,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    buffer = ReplayBuffer(capacity=config.buffer_size, num_channels=encoder.num_channels)

    start_iter = 1
    total_games = 0
    total_positions = 0
    total_steps = 0
    best_iteration = 0
    history: list[dict[str, Any]] = []

    if config.resume is not None:
        ckpt = torch.load(config.resume, map_location=device, weights_only=False)
        candidate_model.load_state_dict(ckpt["model_state_dict"])
        best_model.load_state_dict(ckpt.get("best_model_state_dict", ckpt["model_state_dict"]))
        ckpt_cfg = ckpt.get("train_config") or ckpt.get("config") or {}
        ckpt_optimizer = str(ckpt_cfg.get("optimizer", "adamw")).lower()
        ckpt_schedule = str(ckpt_cfg.get("lr_schedule", "cosine")).lower()
        if "optimizer_state_dict" in ckpt and ckpt_optimizer == config.optimizer.lower():
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            # load_state_dict는 저장 당시 하이퍼파라미터를 덮어쓰므로 현재 설정값을 다시 적용
            for pg in optimizer.param_groups:
                pg["lr"] = float(config.lr)
                pg["initial_lr"] = float(config.lr)
                pg["weight_decay"] = float(config.weight_decay)
                if config.optimizer.lower() == "sgd":
                    pg["momentum"] = float(config.momentum)
        elif "optimizer_state_dict" in ckpt:
            log(
                f"옵티마이저 변경 감지({ckpt_optimizer} -> {config.optimizer}): "
                "옵티마이저 상태를 불러오지 않고 새로 시작합니다."
            )
        if (
            scheduler is not None
            and ckpt_schedule == "cosine"
            and ckpt.get("scheduler_state_dict") is not None
            and ckpt_optimizer == config.optimizer.lower()
        ):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            for pg in optimizer.param_groups:
                pg["lr"] = scheduler.get_last_lr()[0]
        ckpt_iter = int(ckpt.get("iteration", 0))
        ckpt_cfg_iters = int(ckpt_cfg.get("iterations", ckpt_iter))
        if scheduler is not None and config.iterations > ckpt_cfg_iters:
            remaining_iters = max(1, config.iterations - ckpt_iter)
            start_lr = float(config.lr)
            target_min_lr = min(float(config.min_lr), start_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = start_lr
                pg["initial_lr"] = start_lr
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=remaining_iters,
                eta_min=target_min_lr,
            )
            log(
                f"학습 회차 연장 감지({ckpt_iter}/{ckpt_cfg_iters}->{config.iterations}): "
                f"Cosine LR 스케줄 재설정 ({start_lr:.2e} -> {target_min_lr:.2e}, T_max={remaining_iters})"
            )
        start_iter = ckpt_iter + 1
        total_games = int(ckpt.get("total_games", 0))
        total_positions = int(ckpt.get("total_positions", 0))
        total_steps = int(ckpt.get("total_steps", 0))
        best_iteration = int(ckpt.get("best_iteration", 0))
        history = list(ckpt.get("history", []))
        rng = _restore_rng_state(
            rng,
            ckpt.get("rng_state"),
            fallback_seed=config.seed,
            start_iter=start_iter,
        )

        buf_path = config.resume.parent / "replay_buffer.npz"
        if buf_path.exists():
            with np.load(buf_path) as meta:
                buf_iter = int(meta["iteration"]) if "iteration" in meta.files else None
            loaded_n = buffer.load(buf_path)
            if buf_iter is not None and buf_iter != ckpt_iter:
                log(
                    f"[경고] 리플레이 버퍼 회차({buf_iter})가 체크포인트 회차({ckpt_iter})와 다릅니다 "
                    f"(다음 iter={start_iter}, buffer={loaded_n})"
                )
            else:
                log(f"체크포인트 및 리플레이 버퍼 복원 완료: {config.resume} (다음 iter={start_iter}, buffer={loaded_n})")
        else:
            log(f"[경고] 체크포인트만 복원됨(버퍼 파일 없음): {config.resume} (다음 iter={start_iter})")
    else:
        if config.init_from is not None:
            _load_init_weights(config.init_from, candidate_model, encoder, log)
            best_model.load_state_dict(candidate_model.state_dict())
        _save_model_checkpoint(
            output_dir / "best.pt",
            best_model,
            encoder,
            config,
            iteration=0,
            total_games=0,
            total_positions=0,
            total_steps=0,
        )

    num_params = sum(p.numel() for p in candidate_model.parameters())
    log(
        f"AlphaGo Zero 학습 시작 | device={device} | amp={amp_dtype} | "
        f"params={num_params:,} | channels={encoder.num_channels} ({encoder.history_mode}) | "
        f"opt={config.optimizer} | lr_schedule={config.lr_schedule} | iters={start_iter}..{config.iterations} | "
        f"games/iter={config.games_per_iter} | sims={config.self_play_sims}"
    )

    best_eval = DualHeadEvaluator(best_model, encoder, device=device, amp=config.amp)
    cand_eval = DualHeadEvaluator(candidate_model, encoder, device=device, amp=config.amp)
    tb_logger = TensorBoardLogger(default_tb_log_dir(output_dir))
    if tb_logger.active:
        log(f"TensorBoard 로그 디렉토리: {tb_logger.log_dir}")

    # 연속 자가 대국 풀: 이터레이션 경계를 넘어 배치를 항상 가득 채워 꼬리 구간 낭비 제거
    pool_kwargs: dict[str, Any] = dict(
        batch_games=config.self_play_batch_games,
        num_simulations=config.self_play_sims,
        c_puct=config.c_puct,
        dirichlet_alpha=config.dirichlet_alpha,
        dirichlet_epsilon=config.dirichlet_epsilon,
        temp_threshold=config.temp_threshold,
        random_opening_prob=config.random_opening_prob,
        resign_threshold=config.resign_threshold,
        resign_consecutive_moves=config.resign_consecutive_moves,
        resign_disable_prob=config.resign_disable_prob,
        limited_tactics_prob=config.limited_tactics_prob,
    )
    sp_pool: SelfPlayPool | None = None
    sp_parallel: ParallelSelfPlay | None = None
    if config.self_play_workers >= 1:
        pool_kwargs["batch_games"] = config.self_play_worker_batch
        sp_parallel = ParallelSelfPlay(
            num_workers=config.self_play_workers,
            model_config=best_model.config,
            encoder_config=encoder.config,
            device=str(device),
            amp=config.amp,
            pool_kwargs=pool_kwargs,
        )
        log(
            f"병렬 자가 대국 워커 {config.self_play_workers}개 시작 "
            f"(워커당 동시 게임 {config.self_play_worker_batch})"
        )
    else:
        sp_pool = SelfPlayPool(**pool_kwargs)

    try:
        for it in range(start_iter, config.iterations + 1):
            # 1. Self-Play (현재 best_model 사용, 승격 시 진행 중 게임의 탐색 트리는 초기화)
            best_model.eval()
            sp_seed = int(rng.integers(0, 2**31 - 1))
            if sp_parallel is not None:
                sp = sp_parallel.run(
                    best_model,
                    config.games_per_iter,
                    seed=sp_seed,
                    model_version=best_iteration,
                )
            else:
                assert sp_pool is not None
                sp = sp_pool.run(
                    best_eval,
                    config.games_per_iter,
                    seed=sp_seed,
                    model_version=best_iteration,
                )
            buffer.add_samples(sp.states, sp.policies, sp.values)
            total_games += sp.num_games
            total_positions += sp.total_positions

            # 2. Candidate Model 최적화 (초반 작은 버퍼 과적합 방지를 위해 버퍼 크기 기반 스텝 수 상한 적용)
            if scheduler is None:
                step_lr = _step_schedule_lr(config, it)
                for pg in optimizer.param_groups:
                    pg["lr"] = step_lr
            cur_lr = float(optimizer.param_groups[0]["lr"])
            train_t0 = time.perf_counter()
            if len(buffer) >= config.min_buffer_size and config.train_steps_per_iter > 0:
                max_steps_by_buffer = max(1, int((len(buffer) * 2) // max(1, config.batch_size)))
                effective_steps = min(config.train_steps_per_iter, max_steps_by_buffer)
                metrics = _train_steps(
                    candidate_model,
                    buffer,
                    optimizer,
                    num_steps=effective_steps,
                    batch_size=config.batch_size,
                    augment=config.augment,
                    grad_clip=config.grad_clip,
                    value_loss_weight=config.value_loss_weight,
                    device=device,
                    amp_dtype=amp_dtype,
                    scaler=scaler,
                    rng=rng,
                )
                total_steps += effective_steps
            else:
                metrics = {
                    "total_loss": 0.0,
                    "policy_loss": 0.0,
                    "value_loss": 0.0,
                    "decisive_value_loss": 0.0,
                    "draw_mean_abs_pred": 0.0,
                    "draw_pos_ratio": 0.0,
                    "entropy": 0.0,
                    "value_sign_acc": 0.0,
                }
            train_sec = time.perf_counter() - train_t0
            if scheduler is not None:
                scheduler.step()

            # 3. Arena Gatekeeping (Candidate vs Best)
            arena_info: dict[str, Any] | None = None
            promoted = False
            if (
                config.eval_interval > 0
                and (it % config.eval_interval == 0 or it == config.iterations)
                and total_steps > 0
            ):
                candidate_model.eval()
                best_model.eval()
                arena = evaluate_models_batched(
                    cand_eval,
                    best_eval,
                    num_games=config.eval_games,
                    batch_games=config.eval_batch_games,
                    num_simulations=config.eval_sims,
                    c_puct=config.c_puct,
                    eval_temp_moves=config.eval_temp_moves,
                    eval_temperature=config.eval_temperature,
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
                promoted = arena.win_rate >= config.promote_threshold
                tactical = evaluate_tactical_suite(
                    cand_eval,
                    num_simulations=config.eval_sims,
                    c_puct=config.c_puct,
                    seed=config.seed,
                )
                pair_summary = None
                if arena.pair_scores is not None:
                    pair_summary = {
                        "win_pairs": sum(1 for s in arena.pair_scores if s > 1.0),
                        "draw_pairs": sum(1 for s in arena.pair_scores if s == 1.0),
                        "loss_pairs": sum(1 for s in arena.pair_scores if s < 1.0),
                    }
                arena_info = {
                    "win_rate": round(arena.win_rate, 4),
                    "wins": arena.wins,
                    "losses": arena.losses,
                    "draws": arena.draws,
                    "black_wins": arena.candidate_black_wins,
                    "white_wins": arena.candidate_white_wins,
                    "black": {
                        "wins": arena.candidate_black_wins,
                        "losses": arena.candidate_black_losses,
                        "draws": arena.candidate_black_draws,
                    },
                    "white": {
                        "wins": arena.candidate_white_wins,
                        "losses": arena.candidate_white_losses,
                        "draws": arena.candidate_white_draws,
                    },
                    "pair_scores": arena.pair_scores,
                    "pair_summary": pair_summary,
                    "avg_moves": round(arena.avg_moves, 2),
                    "elapsed_sec": round(arena.elapsed_sec, 2),
                    "promoted": promoted,
                    "tactical": tactical,
                }
                if promoted:
                    best_model.load_state_dict(candidate_model.state_dict())
                    best_iteration = it
                    _save_model_checkpoint(
                        output_dir / "best.pt",
                        best_model,
                        encoder,
                        config,
                        iteration=it,
                        total_games=total_games,
                        total_positions=total_positions,
                        total_steps=total_steps,
                    )
                    _save_model_checkpoint(
                        pool_dir / f"iter_{it:04d}.pt",
                        best_model,
                        encoder,
                        config,
                        iteration=it,
                        total_games=total_games,
                        total_positions=total_positions,
                        total_steps=total_steps,
                    )
                elif config.reset_candidate_on_reject:
                    candidate_model.load_state_dict(best_model.state_dict())

                tag = " *PROMOTED*" if promoted else ""
                pair_str = (
                    f", pairs=+{pair_summary['win_pairs']}/={pair_summary['draw_pairs']}/-{pair_summary['loss_pairs']}"
                    if pair_summary is not None
                    else ""
                )
                log(
                    f"[Arena iter {it:03d}/{config.iterations:03d}] Cand vs Best: "
                    f"WR={arena.win_rate * 100:5.1f}% "
                    f"(W={arena.wins}/L={arena.losses}/D={arena.draws}, "
                    f"B={arena.candidate_black_wins}/{arena.candidate_black_losses}/{arena.candidate_black_draws}, "
                    f"W={arena.candidate_white_wins}/{arena.candidate_white_losses}/{arena.candidate_white_draws}"
                    f"{pair_str}, tac={tactical['passed']}/{tactical['total']}, "
                    f"avg_m={arena.avg_moves:.1f}, {arena.elapsed_sec:.1f}s){tag}"
                )

            sp_draw_pos_ratio = float(np.mean(sp.values == 0.0)) if len(sp.values) > 0 else 0.0
            record: dict[str, Any] = {
                "iteration": it,
                "lr": cur_lr,
                "total_games": total_games,
                "total_positions": total_positions,
                "total_steps": total_steps,
                "buffer_size": len(buffer),
                "best_iteration": best_iteration,
                "self_play": {
                    "games": sp.num_games,
                    "black_wins": sp.black_wins,
                    "white_wins": sp.white_wins,
                    "draws": sp.draws,
                    "resigned": sp.resigned_games,
                    "limited_tactics": sp.limited_games,
                    "fp_resigned": sp.false_positive_resigns,
                    "positions": sp.total_positions,
                    "draw_pos_ratio": round(sp_draw_pos_ratio, 4),
                    "avg_moves": round(sp.avg_moves, 2),
                    "elapsed_sec": round(sp.elapsed_sec, 2),
                },
                "train": {
                    "total_loss": round(metrics["total_loss"], 5),
                    "policy_loss": round(metrics["policy_loss"], 5),
                    "value_loss": round(metrics["value_loss"], 5),
                    "decisive_value_loss": round(metrics["decisive_value_loss"], 5),
                    "draw_mean_abs_pred": round(metrics["draw_mean_abs_pred"], 4),
                    "draw_pos_ratio": round(metrics["draw_pos_ratio"], 4),
                    "entropy": round(metrics["entropy"], 4),
                    "value_sign_acc": round(metrics["value_sign_acc"], 4),
                    "elapsed_sec": round(train_sec, 2),
                },
                "arena": arena_info,
            }
            history.append(record)
            tb_logger.log_record(record)

            sp_speed = sp.num_games / sp.elapsed_sec if sp.elapsed_sec > 0 else 0.0
            log(
                f"[Iter {it:03d}/{config.iterations:03d}] lr={cur_lr:.2e} | "
                f"sp: B={sp.black_wins}/W={sp.white_wins}/D={sp.draws} "
                f"(avg_m={sp.avg_moves:.1f}, pos={sp.total_positions}, lt={sp.limited_games}, d_pos={sp_draw_pos_ratio * 100:.1f}%, "
                f"{sp_speed:.2f} g/s, {sp.elapsed_sec:.1f}s) | "
                f"buf={len(buffer)} | "
                f"loss={metrics['total_loss']:.4f} (p={metrics['policy_loss']:.4f}, v={metrics['value_loss']:.4f}, "
                f"v_dec={metrics['decisive_value_loss']:.4f}, d_abs={metrics['draw_mean_abs_pred']:.3f}, "
                f"ent={metrics['entropy']:.3f}, sign={metrics['value_sign_acc'] * 100:.1f}%, {train_sec:.1f}s)"
            )

            # 4. 체크포인트, 버퍼 및 로그 저장 (체크포인트와 버퍼 동기화)
            if (
                config.save_buffer_interval > 0
                and (it % config.save_buffer_interval == 0 or it == config.iterations)
            ):
                buffer.save(output_dir / "replay_buffer.npz", iteration=it)
            _atomic_torch_save(
                {
                    "iteration": it,
                    "total_games": total_games,
                    "total_positions": total_positions,
                    "total_steps": total_steps,
                    "best_iteration": best_iteration,
                    "model_config": candidate_model.config,
                    "encoder_config": encoder.config,
                    "train_config": _serialize_config(config),
                    "model_state_dict": _clone_state_dict_cpu(candidate_model),
                    "best_model_state_dict": _clone_state_dict_cpu(best_model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "rng_state": _capture_rng_state(rng),
                    "history": history,
                },
                output_dir / "last.pt",
            )
            (output_dir / "history.json").write_text(
                json.dumps(history, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    finally:
        if sp_parallel is not None:
            sp_parallel.close()

    tb_logger.close()

    return {
        "output_dir": str(output_dir),
        "best_iteration": best_iteration,
        "total_games": total_games,
        "total_positions": total_positions,
        "total_steps": total_steps,
        "history": history,
    }


def evaluate_checkpoint(
    zero_checkpoint: Path,
    opponent_checkpoint: Path,
    *,
    opponent_type: str = "auto",
    num_games: int = 20,
    batch_games: int = 20,
    num_simulations: int = 100,
    c_puct: float = 1.5,
    eval_temp_moves: int = 4,
    eval_temperature: float = 0.5,
    device: str = "auto",
    amp: bool = True,
    seed: int = 42,
) -> ArenaResult:
    """저장된 AlphaGo Zero 체크포인트를 다른 Zero 모델 또는 AlphaGo 1 정책 모델과 평가합니다."""
    zero_eval = DualHeadEvaluator.from_checkpoint(zero_checkpoint, device=device, amp=amp)

    resolved_type = opponent_type
    if resolved_type == "auto":
        opp_ckpt = torch.load(opponent_checkpoint, map_location="cpu", weights_only=False)
        model_cfg = opp_ckpt.get("model_config") or {}
        resolved_type = "zero" if "value_head_channels" in model_cfg else "alphago-policy"

    if resolved_type == "zero":
        opp_eval = DualHeadEvaluator.from_checkpoint(opponent_checkpoint, device=device, amp=amp)
        res = evaluate_models_batched(
            zero_eval,
            opp_eval,
            num_games=num_games,
            batch_games=batch_games,
            num_simulations=num_simulations,
            c_puct=c_puct,
            eval_temp_moves=eval_temp_moves,
            eval_temperature=eval_temperature,
            seed=seed,
        )
    elif resolved_type == "alphago-policy":
        res = evaluate_vs_alphago_policy(
            zero_eval,
            opponent_checkpoint,
            num_games=num_games,
            batch_games=batch_games,
            num_simulations=num_simulations,
            c_puct=c_puct,
            eval_temp_moves=eval_temp_moves,
            eval_temperature=eval_temperature,
            seed=seed,
        )
    else:
        raise ValueError(f"지원하지 않는 opponent_type입니다: {opponent_type!r}")

    print(
        f"[Eval {zero_checkpoint.name} vs {opponent_checkpoint.name} ({resolved_type})] "
        f"WR={res.win_rate * 100:5.1f}% (W={res.wins}/L={res.losses}/D={res.draws}, "
        f"B={res.candidate_black_wins}, W={res.candidate_white_wins}, "
        f"avg_m={res.avg_moves:.1f}, {res.elapsed_sec:.1f}s)"
    )
    return res


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="15x15 렌주 AlphaGo Zero 학습 및 평가")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML 학습 설정 파일 경로",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="이어서 학습할 last.pt 체크포인트 경로",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="새 run을 이 체크포인트의 모델 가중치로 초기화 (예: SL 초기화 best.pt)",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="체크포인트 출력 디렉토리 (설정 파일 값 대체)")
    parser.add_argument(
        "--eval",
        dest="eval_ckpt",
        type=Path,
        default=None,
        help="학습 대신 지정 체크포인트 평가만 수행",
    )
    parser.add_argument(
        "--opponent",
        type=Path,
        default=Path("checkpoints/alphago/rl_policy/best.pt"),
        help="--eval 모드에서 대국할 상대 체크포인트 경로",
    )
    parser.add_argument(
        "--opponent-type",
        choices=["auto", "zero", "alphago-policy"],
        default="auto",
        help="--eval 상대 모델 유형 (auto: 자동 감지)",
    )
    parser.add_argument("--eval-games", type=int, default=None, help="--eval 대국 수")
    parser.add_argument("--eval-sims", type=int, default=None, help="--eval 수당 시뮬레이션 수")
    parser.add_argument("--device", type=str, default=None, help="실행 장치 (auto/cuda/cpu)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    config = ZeroTrainConfig.from_file(args.config)
    if args.device is not None:
        config.device = args.device
    if args.resume is not None:
        config.resume = args.resume
    if args.init_from is not None:
        config.init_from = args.init_from
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if config.init_from is not None and config.resume is not None:
        raise ValueError("--init-from과 --resume은 함께 쓸 수 없습니다.")

    if args.eval_ckpt is not None:
        evaluate_checkpoint(
            args.eval_ckpt,
            args.opponent,
            opponent_type=args.opponent_type,
            num_games=args.eval_games if args.eval_games is not None else config.eval_games,
            batch_games=config.eval_batch_games,
            num_simulations=args.eval_sims if args.eval_sims is not None else config.eval_sims,
            c_puct=config.c_puct,
            eval_temp_moves=config.eval_temp_moves,
            eval_temperature=config.eval_temperature,
            device=config.device,
            amp=config.amp,
            seed=config.seed,
        )
        return

    train(config)


if __name__ == "__main__":
    main()
