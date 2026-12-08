"""15x15 렌주 MCTS 고속 Rollout 정책 네트워크 학습 및 평가 스크립트.

사용 예시:
    # 기본 설정(src/alphago/train/roll_policy/config.yaml)으로 학습
    uv run python -m src.alphago.train.roll_policy.train

    # 체크포인트 이어서 학습
    uv run python -m src.alphago.train.roll_policy.train --resume checkpoints/alphago/roll_policy/last.pt

    # 저장된 체크포인트로 test 셋 평가만 수행
    uv run python -m src.alphago.train.roll_policy.train --eval checkpoints/alphago/roll_policy/best.pt
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from src.alphago.features import StateEncoder
from src.alphago.train.roll_policy.model import RolloutPolicyNetwork
from src.alphago.train.sl_policy.dataset import SLPolicyDataset
from src.alphago.train.sl_policy.train import (
    build_dataloader,
    evaluate,
    train_one_epoch,
)
from src.common.lr_schedule import restore_cosine_scheduler
from src.common.tensorboard import TensorBoardLogger, default_tb_log_dir
from src.common.utils import resolve_amp_dtype, resolve_device, set_seed


DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass
class RolloutTrainConfig:
    data_dir: Path = Path("dataset/processed")
    output_dir: Path = Path("checkpoints/alphago/roll_policy")

    # 상태 인코더
    history_len: int = 4
    include_forbidden: bool = False

    # 모델 아키텍처
    channels: int = 32
    num_layers: int = 3

    # 학습 하이퍼파라미터
    epochs: int = 5
    batch_size: int = 1024
    lr: float = 3e-3
    min_lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0

    # 데이터셋 및 로더
    num_workers: int = 8
    min_move_idx: int = 0
    rated_only: bool = False
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
    augment: bool = False  # 학습 국면마다 랜덤 D4 대칭 적용 (val/test는 원본)

    # 실행 설정
    device: str = "auto"
    amp: bool = True
    seed: int = 42
    log_interval: int = 200
    resume: Path | None = None
    resume_lr: float | None = None  # resume 시 이 lr에서 남은 epoch 동안 min_lr까지 다시 감소 (None이면 저장된 lr 이어감)
    eval_test: bool = True

    @classmethod
    def from_file(cls, path: str | Path) -> "RolloutTrainConfig":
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

        for key in ("data_dir", "output_dir", "resume"):
            if key in raw and raw[key] is not None:
                raw[key] = Path(raw[key])

        return cls(**raw)


def _serialize_config(config: RolloutTrainConfig) -> dict[str, Any]:
    raw = asdict(config)
    return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


def save_rollout_checkpoint(
    path: Path,
    *,
    model: RolloutPolicyNetwork,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_loss: float,
    best_val_top1: float,
    config: RolloutTrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "best_val_top1": best_val_top1,
        "model_config": model.config,
        "encoder_config": {
            "history_len": config.history_len,
            "include_forbidden": config.include_forbidden,
        },
        "train_config": _serialize_config(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "lr": optimizer.param_groups[0]["lr"],
    }
    torch.save(payload, path)


@torch.inference_mode()
def benchmark_inference_ms(model: RolloutPolicyNetwork, device: torch.device, iters: int = 200) -> float:
    """단일 상태(batch=1) 추론 평균 지연 시간(ms)을 측정합니다."""
    model.eval()
    x = torch.randn(1, model.in_channels, 15, 15, device=device)
    for _ in range(20):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return 1000.0 * (time.perf_counter() - t0) / iters


def train(config: RolloutTrainConfig) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    amp_dtype = resolve_amp_dtype(device, config.amp)
    pin_memory = device.type == "cuda"

    encoder = StateEncoder(
        history_len=config.history_len,
        include_forbidden=config.include_forbidden,
    )

    train_dataset = SLPolicyDataset(
        config.data_dir / "train.npz",
        history_len=config.history_len,
        include_forbidden=config.include_forbidden,
        min_move_idx=config.min_move_idx,
        rated_only=config.rated_only,
        max_samples=config.max_train_samples,
        augment=config.augment,
        seed=config.seed,
    )
    val_dataset = SLPolicyDataset(
        config.data_dir / "val.npz",
        history_len=config.history_len,
        include_forbidden=config.include_forbidden,
        min_move_idx=config.min_move_idx,
        rated_only=config.rated_only,
        max_samples=config.max_val_samples,
    )

    train_loader = build_dataloader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = build_dataloader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )

    model = RolloutPolicyNetwork(
        in_channels=encoder.num_channels,
        channels=config.channels,
        num_layers=config.num_layers,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(config.epochs, 1),
        eta_min=config.min_lr,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(
        device=device.type,
        enabled=(amp_dtype == torch.float16),
    )

    start_epoch = 1
    best_val_loss = float("inf")
    best_val_top1 = 0.0
    history: list[dict[str, Any]] = []
    history_path = config.output_dir / "history.json"

    if config.resume is not None:
        ckpt = torch.load(config.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        scheduler, lr_msg = restore_cosine_scheduler(
            optimizer,
            ckpt["scheduler_state_dict"],
            steps_done=start_epoch - 1,
            total_steps=config.epochs,
            min_lr=config.min_lr,
            resume_lr=config.resume_lr,
        )
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_val_top1 = float(ckpt.get("best_val_top1", 0.0))
        if history_path.exists():
            history = [r for r in json.loads(history_path.read_text(encoding="utf-8")) if r["epoch"] < start_epoch]
        print(f"체크포인트에서 재개합니다: {config.resume} (다음 에폭: {start_epoch}, {lr_msg})", flush=True)

    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"Rollout Policy 학습 시작 | device={device} | amp={amp_dtype} | "
        f"params={num_params:,} | train={len(train_dataset):,} | val={len(val_dataset):,}",
        flush=True,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = config.output_dir / "best.pt"
    last_path = config.output_dir / "last.pt"
    tb_logger = TensorBoardLogger(default_tb_log_dir(config.output_dir))

    for epoch in range(start_epoch, config.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model,  # type: ignore[arg-type]
            train_loader,
            optimizer,
            criterion,
            device,
            amp_dtype=amp_dtype,
            scaler=scaler,
            grad_clip=config.grad_clip,
            epoch=epoch,
            total_epochs=config.epochs,
            log_interval=config.log_interval,
        )
        val_metrics = evaluate(
            model,  # type: ignore[arg-type]
            val_loader,
            criterion,
            device,
            amp_dtype=amp_dtype,
        )
        scheduler.step()

        is_best = val_metrics["loss"] < best_val_loss
        if is_best:
            best_val_loss = val_metrics["loss"]
            best_val_top1 = val_metrics["top1_acc"]
            save_rollout_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                best_val_top1=best_val_top1,
                config=config,
            )

        save_rollout_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            best_val_top1=best_val_top1,
            config=config,
        )

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train": train_metrics,
            "val": val_metrics,
            "is_best": is_best,
        }
        history.append(record)
        tb_logger.log_record(record)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        marker = " *best*" if is_best else ""
        print(
            f"[Epoch {epoch:02d}/{config.epochs:02d}] lr={current_lr:.2e} | "
            f"train loss={train_metrics['loss']:.4f}, top1={100.0 * train_metrics['top1_acc']:.2f}%, "
            f"top5={100.0 * train_metrics['top5_acc']:.2f}% | "
            f"val loss={val_metrics['loss']:.4f}, top1={100.0 * val_metrics['top1_acc']:.2f}%, "
            f"top5={100.0 * val_metrics['top5_acc']:.2f}%{marker}",
            flush=True,
        )

    tb_logger.close()

    result: dict[str, Any] = {
        "best_val_loss": best_val_loss,
        "best_val_top1": best_val_top1,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": history,
    }

    if config.eval_test and best_path.exists() and (config.data_dir / "test.npz").exists():
        best_model, _ = RolloutPolicyNetwork.from_checkpoint(best_path, map_location=device)
        best_model.to(device)
        test_dataset = SLPolicyDataset(
            config.data_dir / "test.npz",
            history_len=config.history_len,
            include_forbidden=config.include_forbidden,
            min_move_idx=config.min_move_idx,
            rated_only=config.rated_only,
            max_samples=config.max_test_samples,
        )
        test_loader = build_dataloader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        )
        test_metrics = evaluate(best_model, test_loader, criterion, device, amp_dtype=amp_dtype)  # type: ignore[arg-type]
        cpu_ms = benchmark_inference_ms(best_model.to("cpu"), torch.device("cpu"), iters=100)
        test_metrics["cpu_latency_ms"] = cpu_ms
        result["test"] = test_metrics
        print(
            f"[Test] loss={test_metrics['loss']:.4f}, "
            f"top1={100.0 * test_metrics['top1_acc']:.2f}%, "
            f"top5={100.0 * test_metrics['top5_acc']:.2f}% | "
            f"cpu_latency={cpu_ms:.3f} ms/move ({test_metrics['samples']:,} positions)",
            flush=True,
        )

    return result


def evaluate_checkpoint(
    checkpoint_path: Path,
    npz_path: Path,
    *,
    batch_size: int = 1024,
    num_workers: int = 4,
    device_str: str = "auto",
    use_amp: bool = True,
    max_samples: int | None = None,
) -> dict[str, float]:
    device = resolve_device(device_str)
    amp_dtype = resolve_amp_dtype(device, use_amp)
    model, ckpt = RolloutPolicyNetwork.from_checkpoint(checkpoint_path, map_location=device)
    model.to(device)

    enc_cfg = ckpt.get("encoder_config", {})
    dataset = SLPolicyDataset(
        npz_path,
        history_len=enc_cfg.get("history_len", 4),
        include_forbidden=enc_cfg.get("include_forbidden", False),
        max_samples=max_samples,
    )
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), device, amp_dtype=amp_dtype)  # type: ignore[arg-type]
    print(
        f"[Eval {npz_path.name}] loss={metrics['loss']:.4f}, "
        f"top1={100.0 * metrics['top1_acc']:.2f}%, "
        f"top5={100.0 * metrics['top5_acc']:.2f}% ({metrics['samples']:,} positions)",
        flush=True,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="15x15 렌주 Rollout 정책 네트워크 학습 스크립트")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="학습 설정 파일 경로 (.yaml)")
    parser.add_argument("--resume", type=Path, default=None, help="이어서 학습할 체크포인트 경로")
    parser.add_argument(
        "--resume-lr",
        type=float,
        default=None,
        help="resume 시 시작 lr (남은 epoch 동안 min_lr까지 Cosine 감소). 생략하면 저장된 lr을 이어감",
    )
    parser.add_argument("--eval", dest="eval_checkpoint", type=Path, default=None, help="test 셋 평가만 수행")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RolloutTrainConfig.from_file(args.config)

    if args.eval_checkpoint is not None:
        evaluate_checkpoint(
            args.eval_checkpoint,
            config.data_dir / "test.npz",
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            device_str=config.device,
            use_amp=config.amp,
            max_samples=config.max_test_samples,
        )
        return

    if args.resume is not None:
        config.resume = args.resume
    if args.resume_lr is not None:
        config.resume_lr = args.resume_lr

    train(config)


if __name__ == "__main__":
    main()
