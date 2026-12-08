"""15x15 렌주 SL(Supervised Learning) 정책 네트워크 학습 및 평가 스크립트.

사용 예시:
    # 기본 설정 파일(src/alphago/train/sl_policy/config.yaml)로 학습
    uv run python -m src.alphago.train.sl_policy.train

    # 커스텀 설정 파일로 학습
    uv run python -m src.alphago.train.sl_policy.train --config path/to/config.yaml

    # 체크포인트 이어서 학습
    uv run python -m src.alphago.train.sl_policy.train --resume checkpoints/alphago/sl_policy/last.pt

    # 저장된 체크포인트로 test 셋 평가만 수행
    uv run python -m src.alphago.train.sl_policy.train --eval checkpoints/alphago/sl_policy/best.pt

    # 가중치만 불러와 새 스케줄로 추가 학습: config에 init_from 지정

    # v2: RenjuNet + Gomocup 코퍼스, D4 증강
    uv run python -m src.alphago.train.sl_policy.train --config src/alphago/train/sl_policy/config_v2.yaml
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.alphago.features import StateEncoder
from src.alphago.train.sl_policy.dataset import SLPolicyDataset
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.common.lr_schedule import restore_cosine_scheduler
from src.common.tensorboard import TensorBoardLogger, default_tb_log_dir
from src.common.utils import resolve_amp_dtype, resolve_device, set_seed


DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass
class TrainConfig:
    data_dir: Path = Path("dataset/processed")
    output_dir: Path = Path("checkpoints/alphago/sl_policy")

    # 상태 인코더 설정
    history_len: int = 4
    include_forbidden: bool = False

    # 모델 아키텍처 설정
    channels: int = 128
    num_blocks: int = 8
    policy_head_channels: int = 2

    # 학습 하이퍼파라미터
    epochs: int = 15
    batch_size: int = 512
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    grad_clip: float = 1.0
    early_stop_patience: int | None = None  # val loss가 이 에폭 수만큼 개선되지 않으면 중단

    # 데이터셋 및 로더 설정
    num_workers: int = 4
    min_move_idx: int = 0
    rated_only: bool = False
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
    augment: bool = False  # 학습 국면마다 랜덤 D4 대칭 적용 (val/test는 원본)
    extra_test_splits: list[str] = field(default_factory=list)  # 예: ["test_gomocup"]

    # 실행 설정
    device: str = "auto"
    amp: bool = True
    seed: int = 42
    log_interval: int = 200
    resume: Path | None = None
    resume_lr: float | None = None  # resume 시 이 lr에서 남은 epoch 동안 min_lr까지 다시 감소 (None이면 저장된 lr 이어감)
    init_from: Path | None = None  # 모델 가중치만 불러와 새 옵티마이저/스케줄로 학습 (추가 학습용)
    eval_test: bool = True

    @classmethod
    def from_file(cls, path: str | Path) -> "TrainConfig":
        """YAML 설정 파일에서 `TrainConfig`를 로드합니다."""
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

        for key in ("data_dir", "output_dir", "resume", "init_from"):
            if key in raw and raw[key] is not None:
                raw[key] = Path(raw[key])

        return cls(**raw)


def compute_topk_correct(logits: torch.Tensor, targets: torch.Tensor) -> tuple[int, int]:
    """배치 내 Top-1, Top-5 정답 개수를 반환합니다."""
    _, top5_preds = logits.topk(5, dim=1)
    matches = top5_preds.eq(targets.unsqueeze(1))
    top1_correct = int(matches[:, 0].sum().item())
    top5_correct = int(matches.any(dim=1).sum().item())
    return top1_correct, top5_correct


def train_one_epoch(
    model: PolicyNetwork,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler,
    grad_clip: float,
    epoch: int,
    total_epochs: int,
    log_interval: int,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_samples = 0
    start_time = time.perf_counter()

    use_autocast = amp_dtype is not None
    num_batches = len(loader)

    for step, (states, targets) in enumerate(loader, start=1):
        states = states.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_size = targets.size(0)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
            logits = model(states)
            loss = criterion(logits, targets)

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

        top1, top5 = compute_topk_correct(logits.detach(), targets)
        total_loss += float(loss.item()) * batch_size
        total_top1 += top1
        total_top5 += top5
        total_samples += batch_size

        if log_interval > 0 and (step % log_interval == 0 or step == num_batches):
            elapsed = time.perf_counter() - start_time
            samples_per_sec = total_samples / max(elapsed, 1e-6)
            print(
                f"  [Epoch {epoch:02d}/{total_epochs:02d}] "
                f"step {step:5d}/{num_batches:5d} | "
                f"loss {total_loss / total_samples:.4f} | "
                f"top1 {100.0 * total_top1 / total_samples:5.2f}% | "
                f"top5 {100.0 * total_top5 / total_samples:5.2f}% | "
                f"{samples_per_sec:,.0f} pos/s",
                flush=True,
            )

    elapsed = time.perf_counter() - start_time
    return {
        "loss": total_loss / max(total_samples, 1),
        "top1_acc": total_top1 / max(total_samples, 1),
        "top5_acc": total_top5 / max(total_samples, 1),
        "samples": total_samples,
        "elapsed_sec": elapsed,
    }


@torch.inference_mode()
def evaluate(
    model: PolicyNetwork,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_samples = 0
    start_time = time.perf_counter()

    use_autocast = amp_dtype is not None

    for states, targets in loader:
        states = states.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_size = targets.size(0)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
            logits = model(states)
            loss = criterion(logits, targets)

        top1, top5 = compute_topk_correct(logits, targets)
        total_loss += float(loss.item()) * batch_size
        total_top1 += top1
        total_top5 += top5
        total_samples += batch_size

    elapsed = time.perf_counter() - start_time
    return {
        "loss": total_loss / max(total_samples, 1),
        "top1_acc": total_top1 / max(total_samples, 1),
        "top5_acc": total_top5 / max(total_samples, 1),
        "samples": total_samples,
        "elapsed_sec": elapsed,
    }


def _serialize_config(config: TrainConfig) -> dict[str, Any]:
    raw = asdict(config)
    return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


def save_checkpoint(
    path: Path,
    *,
    model: PolicyNetwork,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_loss: float,
    best_val_top1: float,
    config: TrainConfig,
    epochs_since_best: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "best_val_top1": best_val_top1,
        "epochs_since_best": epochs_since_best,
        "lr": optimizer.param_groups[0]["lr"],
        "model_config": model.config,
        "encoder_config": {
            "history_len": config.history_len,
            "include_forbidden": config.include_forbidden,
        },
        "train_config": _serialize_config(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    torch.save(payload, path)


def build_dataloader(
    dataset: SLPolicyDataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


def train(config: TrainConfig) -> dict[str, Any]:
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

    model = PolicyNetwork(
        in_channels=encoder.num_channels,
        channels=config.channels,
        num_blocks=config.num_blocks,
        policy_head_channels=config.policy_head_channels,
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
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(
        device=device.type,
        enabled=(amp_dtype == torch.float16),
    )

    start_epoch = 1
    best_val_loss = float("inf")
    best_val_top1 = 0.0
    history: list[dict[str, Any]] = []
    epochs_since_best = 0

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
        epochs_since_best = int(ckpt.get("epochs_since_best", 0))
        history_file = config.output_dir / "history.json"
        if history_file.exists():
            history = [r for r in json.loads(history_file.read_text(encoding="utf-8")) if r["epoch"] < start_epoch]
        print(f"체크포인트에서 재개합니다: {config.resume} (다음 에폭: {start_epoch}, {lr_msg})", flush=True)
    elif config.init_from is not None:
        init = torch.load(config.init_from, map_location=device, weights_only=False)
        model.load_state_dict(init["model_state_dict"])
        print(f"초기 가중치 로드: {config.init_from} (lr {config.lr:.1e} → {config.min_lr:.1e}, {config.epochs} epoch)")

    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"SL Policy 학습 시작 | device={device} | amp={amp_dtype} | "
        f"params={num_params:,} | train={len(train_dataset):,} | val={len(val_dataset):,} | "
        f"augment={config.augment}",
        flush=True,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = config.output_dir / "best.pt"
    last_path = config.output_dir / "last.pt"
    tb_logger = TensorBoardLogger(default_tb_log_dir(config.output_dir))

    for epoch in range(start_epoch, config.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model,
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
            model,
            val_loader,
            eval_criterion,
            device,
            amp_dtype=amp_dtype,
        )
        scheduler.step()

        is_best = val_metrics["loss"] < best_val_loss
        epochs_since_best = 0 if is_best else epochs_since_best + 1
        if is_best:
            best_val_loss = val_metrics["loss"]
            best_val_top1 = val_metrics["top1_acc"]
            save_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_loss=best_val_loss,
                best_val_top1=best_val_top1,
                config=config,
                epochs_since_best=epochs_since_best,
            )

        save_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            best_val_top1=best_val_top1,
            config=config,
            epochs_since_best=epochs_since_best,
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
        (config.output_dir / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        marker = " *best*" if is_best else ""
        print(
            f"[Epoch {epoch:02d}/{config.epochs:02d}] lr={current_lr:.2e} | "
            f"train loss={train_metrics['loss']:.4f}, top1={100.0 * train_metrics['top1_acc']:.2f}%, "
            f"top5={100.0 * train_metrics['top5_acc']:.2f}% | "
            f"val loss={val_metrics['loss']:.4f}, top1={100.0 * val_metrics['top1_acc']:.2f}%, "
            f"top5={100.0 * val_metrics['top5_acc']:.2f}%{marker}",
            flush=True,
        )

        if config.early_stop_patience is not None and epochs_since_best >= config.early_stop_patience:
            print(f"val loss가 {epochs_since_best} 에폭 동안 개선되지 않아 조기 종료합니다.", flush=True)
            break

    tb_logger.close()

    result: dict[str, Any] = {
        "best_val_loss": best_val_loss,
        "best_val_top1": best_val_top1,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": history,
    }

    if config.eval_test and best_path.exists():
        final_eval: dict[str, Any] = {}
        for split in ["test", *config.extra_test_splits]:
            npz_path = config.data_dir / f"{split}.npz"
            if not npz_path.exists():
                print(f"[{split}] {npz_path} 없음, 건너뜀", flush=True)
                continue
            final_eval[split] = evaluate_checkpoint(
                best_path,
                npz_path,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                device_str=config.device,
                use_amp=config.amp,
                max_samples=config.max_test_samples,
            )
        result.update(final_eval)
        (config.output_dir / "final_eval.json").write_text(json.dumps(final_eval, indent=2), encoding="utf-8")

    return result


def evaluate_checkpoint(
    checkpoint_path: Path,
    npz_path: Path,
    *,
    batch_size: int = 512,
    num_workers: int = 4,
    device_str: str = "auto",
    use_amp: bool = True,
    max_samples: int | None = None,
) -> dict[str, float]:
    """저장된 SL 체크포인트를 지정한 .npz 분할 파일에서 평가합니다."""
    device = resolve_device(device_str)
    amp_dtype = resolve_amp_dtype(device, use_amp)
    model, ckpt = PolicyNetwork.from_checkpoint(checkpoint_path, map_location=device)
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
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), device, amp_dtype=amp_dtype)
    print(
        f"[Eval {npz_path.name}] loss={metrics['loss']:.4f}, "
        f"top1={100.0 * metrics['top1_acc']:.2f}%, "
        f"top5={100.0 * metrics['top5_acc']:.2f}% "
        f"({metrics['samples']:,} positions)",
        flush=True,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="15x15 렌주 SL 정책 네트워크 학습 스크립트")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="학습 설정 파일 경로 (.yaml)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="이어서 학습할 체크포인트 경로",
    )
    parser.add_argument(
        "--resume-lr",
        type=float,
        default=None,
        help="resume 시 시작 lr (남은 epoch 동안 min_lr까지 Cosine 감소). 생략하면 저장된 lr을 이어감",
    )
    parser.add_argument(
        "--eval",
        dest="eval_checkpoint",
        type=Path,
        default=None,
        help="학습 없이 지정한 체크포인트로 test 셋 평가만 수행",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig.from_file(args.config)

    if args.eval_checkpoint is not None:
        for split in ["test", *config.extra_test_splits]:
            evaluate_checkpoint(
                args.eval_checkpoint,
                config.data_dir / f"{split}.npz",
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
