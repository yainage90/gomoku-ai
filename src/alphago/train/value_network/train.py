"""15x15 렌주 Value Network 학습 및 평가 스크립트.

사용 예시:
    # 기본 설정(src/alphago/train/value_network/config.yaml)으로 학습
    uv run python -m src.alphago.train.value_network.train

    # 체크포인트 이어서 학습
    uv run python -m src.alphago.train.value_network.train --resume checkpoints/alphago/value_network/last.pt

    # 저장된 체크포인트로 test 셋 평가만 수행
    uv run python -m src.alphago.train.value_network.train --eval checkpoints/alphago/value_network/best.pt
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
from torch.utils.data import DataLoader

from src.alphago.features import StateEncoder
from src.alphago.train.value_network.dataset import ValueDataset
from src.alphago.train.value_network.generate_data import generate_selfplay_dataset
from src.alphago.train.value_network.model import ValueNetwork
from src.common.lr_schedule import restore_cosine_scheduler
from src.common.tensorboard import TensorBoardLogger, default_tb_log_dir
from src.common.utils import resolve_amp_dtype, resolve_device, set_seed


DEFAULT_CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass
class ValueTrainConfig:
    data_dir: Path = Path("dataset/processed")
    selfplay_dir: Path | None = Path("dataset/selfplay")
    output_dir: Path = Path("checkpoints/alphago/value_network")

    # 백본 전이 및 자가 대국 데이터 생성
    init_trunk_checkpoint: Path | None = Path("checkpoints/alphago/rl_policy/best.pt")
    rl_checkpoint: Path = Path("checkpoints/alphago/rl_policy/best.pt")
    sl_checkpoint: Path | None = Path("checkpoints/alphago/sl_policy/best.pt")
    auto_generate_selfplay: bool = True
    selfplay_train_games: int = 12000
    selfplay_val_games: int = 1000
    selfplay_batch_games: int = 256
    max_sl_opening_moves: int = 14
    rl_temperature: float = 0.7

    # 상태 인코더
    history_len: int = 4
    include_forbidden: bool = False

    # 모델 아키텍처
    channels: int = 128
    num_blocks: int = 8
    value_head_channels: int = 1
    value_hidden_dim: int = 256

    # 데이터 샘플링
    min_move_idx: int = 4
    positions_per_game_train: int = 2
    positions_per_game_val: int = 2
    augment: bool = True
    include_draws: bool = True
    max_train_games: int | None = None
    max_val_games: int | None = None
    max_test_games: int | None = None

    # 학습 하이퍼파라미터
    epochs: int = 20
    batch_size: int = 512
    lr: float = 5e-4
    min_lr: float = 1e-5
    weight_decay: float = 5e-4
    grad_clip: float = 1.0

    # 로더 및 실행 설정
    num_workers: int = 4
    device: str = "auto"
    amp: bool = True
    seed: int = 42
    log_interval: int = 100
    resume: Path | None = None
    resume_lr: float | None = None  # resume 시 이 lr에서 남은 epoch 동안 min_lr까지 다시 감소 (None이면 저장된 lr 이어감)
    eval_test: bool = True

    @classmethod
    def from_file(cls, path: str | Path) -> "ValueTrainConfig":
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

        path_keys = (
            "data_dir",
            "selfplay_dir",
            "output_dir",
            "init_trunk_checkpoint",
            "rl_checkpoint",
            "sl_checkpoint",
            "resume",
        )
        for key in path_keys:
            if key in raw and raw[key] is not None:
                raw[key] = Path(raw[key])

        return cls(**raw)


def _serialize_config(config: ValueTrainConfig) -> dict[str, Any]:
    raw = asdict(config)
    return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


def _build_loader(
    dataset: ValueDataset,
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


def _compute_sign_correct(preds: torch.Tensor, targets: torch.Tensor) -> tuple[int, int]:
    """승패가 갈린 국면(target != 0)에서 부호(승자) 예측 정답 수와 전체 수를 반환합니다."""
    decisive = targets != 0
    total = int(decisive.sum().item())
    if total == 0:
        return 0, 0
    correct = int(((preds[decisive] * targets[decisive]) > 0).sum().item())
    return correct, total


def train_one_epoch(
    model: ValueNetwork,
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
    total_mse = 0.0
    total_mae = 0.0
    total_sign_correct = 0
    total_decisive = 0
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
            preds = model(states)
            loss = criterion(preds.float(), targets.float())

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

        preds_d = preds.detach().float()
        total_mse += float(loss.item()) * batch_size
        total_mae += float((preds_d - targets).abs().sum().item())
        sc, dec = _compute_sign_correct(preds_d, targets)
        total_sign_correct += sc
        total_decisive += dec
        total_samples += batch_size

        if log_interval > 0 and (step % log_interval == 0 or step == num_batches):
            elapsed = time.perf_counter() - start_time
            sps = total_samples / max(elapsed, 1e-6)
            print(
                f"  [Epoch {epoch:02d}/{total_epochs:02d}] "
                f"step {step:4d}/{num_batches:4d} | "
                f"mse {total_mse / total_samples:.4f} | "
                f"mae {total_mae / total_samples:.4f} | "
                f"sign_acc {100.0 * total_sign_correct / max(total_decisive, 1):5.2f}% | "
                f"{sps:,.0f} pos/s",
                flush=True,
            )

    elapsed = time.perf_counter() - start_time
    return {
        "mse": total_mse / max(total_samples, 1),
        "mae": total_mae / max(total_samples, 1),
        "sign_acc": total_sign_correct / max(total_decisive, 1),
        "samples": total_samples,
        "elapsed_sec": elapsed,
    }


@torch.inference_mode()
def evaluate(
    model: ValueNetwork,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_sign_correct = 0
    total_decisive = 0
    total_samples = 0
    start_time = time.perf_counter()

    use_autocast = amp_dtype is not None
    for states, targets in loader:
        states = states.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        batch_size = targets.size(0)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
            preds = model(states)
            loss = criterion(preds.float(), targets.float())

        preds_f = preds.float()
        total_mse += float(loss.item()) * batch_size
        total_mae += float((preds_f - targets).abs().sum().item())
        sc, dec = _compute_sign_correct(preds_f, targets)
        total_sign_correct += sc
        total_decisive += dec
        total_samples += batch_size

    elapsed = time.perf_counter() - start_time
    return {
        "mse": total_mse / max(total_samples, 1),
        "mae": total_mae / max(total_samples, 1),
        "sign_acc": total_sign_correct / max(total_decisive, 1),
        "samples": total_samples,
        "elapsed_sec": elapsed,
    }


def save_value_checkpoint(
    path: Path,
    *,
    model: ValueNetwork,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_mse: float,
    best_val_sign_acc: float,
    config: ValueTrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_val_mse": best_val_mse,
        "best_val_sign_acc": best_val_sign_acc,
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


def train(config: ValueTrainConfig) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    amp_dtype = resolve_amp_dtype(device, config.amp)
    pin_memory = device.type == "cuda"

    # 필요 시 RL 자가 대국 데이터셋 자동 생성
    train_paths: list[Path] = []
    val_paths: list[Path] = []
    human_train = config.data_dir / "train.npz"
    human_val = config.data_dir / "val.npz"
    if human_train.exists():
        train_paths.append(human_train)
    if human_val.exists():
        val_paths.append(human_val)

    if config.selfplay_dir is not None:
        sp_train = config.selfplay_dir / "train.npz"
        sp_val = config.selfplay_dir / "val.npz"
        if not (sp_train.exists() and sp_val.exists()) and config.auto_generate_selfplay:
            generate_selfplay_dataset(
                config.rl_checkpoint,
                config.sl_checkpoint,
                config.selfplay_dir,
                num_train_games=config.selfplay_train_games,
                num_val_games=config.selfplay_val_games,
                batch_games=config.selfplay_batch_games,
                max_sl_opening_moves=config.max_sl_opening_moves,
                rl_temperature=config.rl_temperature,
                device_str=config.device,
                use_amp=config.amp,
                seed=config.seed,
            )
        if sp_train.exists():
            train_paths.append(sp_train)
        if sp_val.exists():
            val_paths.append(sp_val)

    if not train_paths:
        raise FileNotFoundError("학습용 .npz 데이터셋을 찾을 수 없습니다.")

    encoder = StateEncoder(
        history_len=config.history_len,
        include_forbidden=config.include_forbidden,
    )

    train_dataset = ValueDataset(
        train_paths,
        history_len=config.history_len,
        include_forbidden=config.include_forbidden,
        min_move_idx=config.min_move_idx,
        positions_per_game=config.positions_per_game_train,
        random_position=True,
        augment=config.augment,
        include_draws=config.include_draws,
        max_games=config.max_train_games,
        seed=config.seed,
    )
    val_dataset = ValueDataset(
        val_paths if val_paths else train_paths,
        history_len=config.history_len,
        include_forbidden=config.include_forbidden,
        min_move_idx=config.min_move_idx,
        positions_per_game=config.positions_per_game_val,
        random_position=False,
        augment=False,
        include_draws=config.include_draws,
        max_games=config.max_val_games,
        seed=config.seed + 1,
    )

    train_loader = _build_loader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = _build_loader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
    )

    model = ValueNetwork(
        in_channels=encoder.num_channels,
        channels=config.channels,
        num_blocks=config.num_blocks,
        value_head_channels=config.value_head_channels,
        value_hidden_dim=config.value_hidden_dim,
    ).to(device)

    if config.resume is None and config.init_trunk_checkpoint is not None and config.init_trunk_checkpoint.exists():
        loaded = model.load_trunk_from_policy(config.init_trunk_checkpoint, map_location=device)
        print(f"정책 네트워크 백본 가중치 전이 완료: {config.init_trunk_checkpoint} ({loaded} tensors)", flush=True)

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
    criterion = nn.MSELoss()
    scaler = torch.amp.GradScaler(
        device=device.type,
        enabled=(amp_dtype == torch.float16),
    )

    start_epoch = 1
    best_val_mse = float("inf")
    best_val_sign_acc = 0.0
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
        best_val_mse = float(ckpt.get("best_val_mse", float("inf")))
        best_val_sign_acc = float(ckpt.get("best_val_sign_acc", 0.0))
        if history_path.exists():
            history = [r for r in json.loads(history_path.read_text(encoding="utf-8")) if r["epoch"] < start_epoch]
        print(f"체크포인트에서 재개합니다: {config.resume} (다음 에폭: {start_epoch}, {lr_msg})", flush=True)

    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"Value Network 학습 시작 | device={device} | amp={amp_dtype} | "
        f"params={num_params:,} | train={len(train_dataset):,} ({train_dataset.num_games:,} games) | "
        f"val={len(val_dataset):,} ({val_dataset.num_games:,} games)",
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
            criterion,
            device,
            amp_dtype=amp_dtype,
        )
        scheduler.step()

        is_best = val_metrics["mse"] < best_val_mse
        if is_best:
            best_val_mse = val_metrics["mse"]
            best_val_sign_acc = val_metrics["sign_acc"]
            save_value_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_mse=best_val_mse,
                best_val_sign_acc=best_val_sign_acc,
                config=config,
            )

        save_value_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_mse=best_val_mse,
            best_val_sign_acc=best_val_sign_acc,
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
            f"train mse={train_metrics['mse']:.4f}, sign={100.0 * train_metrics['sign_acc']:.2f}% | "
            f"val mse={val_metrics['mse']:.4f}, mae={val_metrics['mae']:.4f}, "
            f"sign={100.0 * val_metrics['sign_acc']:.2f}%{marker}",
            flush=True,
        )

    tb_logger.close()

    result: dict[str, Any] = {
        "best_val_mse": best_val_mse,
        "best_val_sign_acc": best_val_sign_acc,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": history,
    }

    test_npz = config.data_dir / "test.npz"
    if config.eval_test and best_path.exists() and test_npz.exists():
        best_model, _ = ValueNetwork.from_checkpoint(best_path, map_location=device)
        best_model.to(device)
        test_dataset = ValueDataset(
            test_npz,
            history_len=config.history_len,
            include_forbidden=config.include_forbidden,
            min_move_idx=config.min_move_idx,
            positions_per_game=config.positions_per_game_val,
            random_position=False,
            augment=False,
            include_draws=config.include_draws,
            max_games=config.max_test_games,
            seed=config.seed + 2,
        )
        test_loader = _build_loader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        )
        test_metrics = evaluate(best_model, test_loader, criterion, device, amp_dtype=amp_dtype)
        result["test"] = test_metrics
        print(
            f"[Test] mse={test_metrics['mse']:.4f}, mae={test_metrics['mae']:.4f}, "
            f"sign={100.0 * test_metrics['sign_acc']:.2f}% ({test_metrics['samples']:,} positions)",
            flush=True,
        )

    return result


def evaluate_checkpoint(
    checkpoint_path: Path,
    npz_path: Path,
    *,
    batch_size: int = 512,
    num_workers: int = 4,
    device_str: str = "auto",
    use_amp: bool = True,
    max_games: int | None = None,
) -> dict[str, float]:
    device = resolve_device(device_str)
    amp_dtype = resolve_amp_dtype(device, use_amp)
    model, ckpt = ValueNetwork.from_checkpoint(checkpoint_path, map_location=device)
    model.to(device)

    enc_cfg = ckpt.get("encoder_config", {})
    dataset = ValueDataset(
        npz_path,
        history_len=enc_cfg.get("history_len", 4),
        include_forbidden=enc_cfg.get("include_forbidden", False),
        positions_per_game=2,
        random_position=False,
        augment=False,
        max_games=max_games,
    )
    loader = _build_loader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    metrics = evaluate(model, loader, nn.MSELoss(), device, amp_dtype=amp_dtype)
    print(
        f"[Eval {npz_path.name}] mse={metrics['mse']:.4f}, mae={metrics['mae']:.4f}, "
        f"sign={100.0 * metrics['sign_acc']:.2f}% ({metrics['samples']:,} positions)",
        flush=True,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="15x15 렌주 Value Network 학습 스크립트")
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
    config = ValueTrainConfig.from_file(args.config)

    if args.eval_checkpoint is not None:
        evaluate_checkpoint(
            args.eval_checkpoint,
            config.data_dir / "test.npz",
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            device_str=config.device,
            use_amp=config.amp,
            max_games=config.max_test_games,
        )
        return

    if args.resume is not None:
        config.resume = args.resume
    if args.resume_lr is not None:
        config.resume_lr = args.resume_lr

    train(config)


if __name__ == "__main__":
    main()
