"""기보 지도학습으로 AlphaGo Zero `DualHeadResNet`(policy + value)을 초기화합니다.

결과 체크포인트는 AlphaGo Zero 체크포인트와 같은 형식(model_config / encoder_config / model_state_dict)이라
`train.py --init-from`이나 `DualHeadResNet.from_checkpoint`로 바로 불러올 수 있습니다.

사용 예:
    uv run python -m src.alphago_zero.train.sl_init
    uv run python -m src.alphago_zero.train.sl_init --resume checkpoints/alphago_zero_sl/last.pt
    # 수렴이 덜 됐을 때: best 가중치에서 새 cosine 주기로 추가 학습
    uv run python -m src.alphago_zero.train.sl_init --init-from checkpoints/alphago_zero_sl/best.pt \
        --epochs 4 --lr 3e-4 --output-dir checkpoints/alphago_zero_sl/ext1
    uv run python -m src.alphago_zero.train.sl_init --eval checkpoints/alphago_zero_sl/best.pt
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.alphago_zero.features import ZeroStateEncoder
from src.alphago_zero.model import DualHeadResNet
from src.alphago_zero.train.sl_dataset import ZeroSLDataset
from src.common.tensorboard import TensorBoardLogger, default_tb_log_dir
from src.common.utils import resolve_amp_dtype, resolve_device, set_seed

DEFAULT_CONFIG_PATH = Path(__file__).with_name("sl_init_config.yaml")


@dataclass
class SLInitConfig:
    data_dir: Path = Path("dataset/corpus")
    output_dir: Path = Path("checkpoints/alphago_zero_sl")

    # 인코더/모델 (AlphaGo Zero config.yaml과 반드시 동일)
    history_mode: str = "compact"
    history_steps: int = 8
    include_forbidden: bool = True
    channels: int = 128
    num_blocks: int = 10
    policy_head_channels: int = 32
    value_head_channels: int = 32
    value_hidden_dim: int = 256

    # 데이터
    value_positions_per_game: float | None = 8.0
    source_repeat: dict[str, int] = field(default_factory=lambda: {"gomocup": 3})
    gomocup_min_elo_quantile: float = 0.0
    num_workers: int = 6
    max_train_samples: int | None = None
    max_eval_samples: int | None = None

    # 최적화
    epochs: int = 12
    batch_size: int = 512
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_steps: int = 1000
    weight_decay: float = 1e-4
    value_loss_weight: float = 0.25
    label_smoothing: float = 0.0
    grad_clip: float = 1.0
    early_stop_patience: int = 3

    device: str = "auto"
    amp: bool = True
    compile: bool = False  # sm_120 + inductor에서 backward NaN 확인됨
    seed: int = 42
    log_interval: int = 500
    resume: Path | None = None
    init_from: Path | None = None  # 모델 가중치만 불러와 새 옵티마이저/스케줄로 학습 (추가 학습용)

    @classmethod
    def from_file(cls, path: str | Path) -> "SLInitConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        valid = {f.name for f in fields(cls)}
        unknown = set(raw) - valid
        if unknown:
            raise ValueError(f"알 수 없는 설정 항목입니다: {sorted(unknown)}")
        for key in ("data_dir", "output_dir", "resume", "init_from"):
            if raw.get(key) is not None:
                raw[key] = Path(raw[key])
        return cls(**raw)


def _serialize(config: SLInitConfig) -> dict[str, Any]:
    return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}


def build_encoder(config: SLInitConfig) -> ZeroStateEncoder:
    return ZeroStateEncoder(
        history_mode=config.history_mode,  # type: ignore[arg-type]
        history_steps=config.history_steps,
        include_forbidden=config.include_forbidden,
    )


def build_model(config: SLInitConfig, encoder: ZeroStateEncoder) -> DualHeadResNet:
    return DualHeadResNet(
        in_channels=encoder.num_channels,
        channels=config.channels,
        num_blocks=config.num_blocks,
        policy_head_channels=config.policy_head_channels,
        value_head_channels=config.value_head_channels,
        value_hidden_dim=config.value_hidden_dim,
    )


def _loader(ds: ZeroSLDataset, config: SLInitConfig, *, shuffle: bool, pin: bool) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=pin,
        persistent_workers=config.num_workers > 0,
        prefetch_factor=4 if config.num_workers > 0 else None,
        drop_last=shuffle,
    )


def _compute_losses(
    model: nn.Module,
    planes: torch.Tensor,
    actions: torch.Tensor,
    z: torch.Tensor,
    vmask: torch.Tensor,
    label_smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, value = model(planes.float())
    policy_loss = F.cross_entropy(logits.float(), actions, label_smoothing=label_smoothing)
    sq = (value.float() - z) ** 2
    value_loss = (sq * vmask).sum() / vmask.sum().clamp_min(1.0)
    return logits, value, policy_loss, value_loss


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    n = 0
    p_loss = 0.0
    top1 = 0
    top5 = 0
    v_sq = 0.0
    v_n = 0.0
    sign_ok = 0.0
    sign_n = 0.0
    for planes, actions, z, vmask in loader:
        planes = planes.to(device, non_blocking=True)
        actions = actions.to(device, non_blocking=True)
        z = z.to(device, non_blocking=True).float()
        vmask = vmask.to(device, non_blocking=True).float()
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits, value, pl, _ = _compute_losses(model, planes, actions, z, vmask, 0.0)
        b = actions.size(0)
        n += b
        p_loss += float(pl) * b
        top5_pred = logits.topk(5, dim=1).indices
        hit = top5_pred.eq(actions.unsqueeze(1))
        top1 += int(hit[:, 0].sum())
        top5 += int(hit.any(dim=1).sum())
        v = value.float()
        v_sq += float(((v - z) ** 2 * vmask).sum())
        v_n += float(vmask.sum())
        decisive = vmask * (z != 0).float()
        sign_ok += float(((torch.sign(v) == torch.sign(z)).float() * decisive).sum())
        sign_n += float(decisive.sum())
    return {
        "policy_loss": p_loss / max(n, 1),
        "top1": top1 / max(n, 1),
        "top5": top5 / max(n, 1),
        "value_mse": v_sq / max(v_n, 1.0),
        "value_sign_acc": sign_ok / max(sign_n, 1.0),
        "samples": n,
    }


def _save(path: Path, model: DualHeadResNet, encoder: ZeroStateEncoder, config: SLInitConfig, **extra: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": model.config,
            "encoder_config": encoder.config,
            "train_config": _serialize(config),
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "sl_init": True,
            **extra,
        },
        path,
    )


def _eval_datasets(config: SLInitConfig, encoder: ZeroStateEncoder) -> dict[str, ZeroSLDataset]:
    out = {}
    for name in ("val", "test", "test_gomocup"):
        p = config.data_dir / f"{name}.npz"
        if p.exists():
            out[name] = ZeroSLDataset(p, encoder, max_samples=config.max_eval_samples, seed=config.seed)
    return out


def train(config: SLInitConfig) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    amp_dtype = resolve_amp_dtype(device, config.amp)
    pin = device.type == "cuda"
    out_dir = config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    encoder = build_encoder(config)
    model = build_model(config, encoder).to(device).to(memory_format=torch.channels_last)
    # 학습/평가 forward는 컴파일된 래퍼, 저장은 원본 모듈(state_dict 키 유지)
    fmodel = torch.compile(model) if (config.compile and device.type == "cuda") else model

    train_ds = ZeroSLDataset(
        config.data_dir / "train.npz",
        encoder,
        augment=True,
        value_positions_per_game=config.value_positions_per_game,
        source_repeat=config.source_repeat,
        gomocup_min_elo_quantile=config.gomocup_min_elo_quantile,
        max_samples=config.max_train_samples,
        seed=config.seed,
    )
    eval_ds = _eval_datasets(config, encoder)
    train_loader = _loader(train_ds, config, shuffle=True, pin=pin)
    eval_loaders = {k: _loader(v, config, shuffle=False, pin=pin) for k, v in eval_ds.items()}

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * config.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < config.warmup_steps:
            return (step + 1) / config.warmup_steps
        progress = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
        floor = config.min_lr / config.lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    start_epoch = 1
    best_val = float("inf")
    bad_epochs = 0
    history: list[dict[str, Any]] = []
    if config.resume is not None:
        ckpt = torch.load(config.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val = float(ckpt.get("best_val", best_val))
        bad_epochs = int(ckpt.get("bad_epochs", 0))
        history = list(ckpt.get("history", []))
        log(f"재개: {config.resume} (다음 epoch={start_epoch})")
    elif config.init_from is not None:
        init = torch.load(config.init_from, map_location=device, weights_only=False)
        if dict(init["model_config"]) != dict(model.config):
            raise ValueError(f"모델 구조 불일치: {init['model_config']} vs {model.config}")
        model.load_state_dict(init["model_state_dict"])
        log(f"초기 가중치 로드: {config.init_from} (peak lr {config.lr:.1e}, {config.epochs} epoch)")

    tb = TensorBoardLogger(default_tb_log_dir(out_dir))
    log(
        f"train 국면 {len(train_ds):,} | steps/epoch {steps_per_epoch:,} | "
        + " | ".join(f"{k} {len(v):,}" for k, v in eval_ds.items())
        + f" | device {device} amp {amp_dtype}"
    )

    for epoch in range(start_epoch, config.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        acc = {"p": 0.0, "v": 0.0, "top1": 0, "n": 0}
        for step, (planes, actions, z, vmask) in enumerate(train_loader, start=1):
            planes = planes.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            actions = actions.to(device, non_blocking=True)
            z = z.to(device, non_blocking=True).float()
            vmask = vmask.to(device, non_blocking=True).float()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, _, pl, vl = _compute_losses(fmodel, planes, actions, z, vmask, config.label_smoothing)
                loss = pl + config.value_loss_weight * vl
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if config.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            b = actions.size(0)
            acc["p"] += float(pl.detach()) * b
            acc["v"] += float(vl.detach()) * b
            acc["top1"] += int((logits.argmax(1) == actions).sum())
            acc["n"] += b
            if config.log_interval > 0 and step % config.log_interval == 0:
                el = time.perf_counter() - t0
                log(
                    f"  [epoch {epoch:02d}] step {step:6d}/{steps_per_epoch} | "
                    f"p {acc['p'] / acc['n']:.4f} v {acc['v'] / acc['n']:.4f} "
                    f"top1 {100 * acc['top1'] / acc['n']:.2f}% | lr {scheduler.get_last_lr()[0]:.2e} | "
                    f"{acc['n'] / el:,.0f} pos/s"
                )

        train_stats = {
            "policy_loss": acc["p"] / max(acc["n"], 1),
            "value_loss": acc["v"] / max(acc["n"], 1),
            "top1": acc["top1"] / max(acc["n"], 1),
            "elapsed_sec": time.perf_counter() - t0,
        }
        val = evaluate(fmodel, eval_loaders["val"], device, amp_dtype)
        val_obj = val["policy_loss"] + config.value_loss_weight * val["value_mse"]
        record = {"epoch": epoch, "train": train_stats, "val": val, "val_objective": val_obj}
        history.append(record)
        tb.log_record(record)
        log(
            f"[epoch {epoch:02d}] train p {train_stats['policy_loss']:.4f} v {train_stats['value_loss']:.4f} | "
            f"val p {val['policy_loss']:.4f} top1 {100 * val['top1']:.2f}% top5 {100 * val['top5']:.2f}% "
            f"v_mse {val['value_mse']:.4f} sign {100 * val['value_sign_acc']:.2f}% | "
            f"{train_stats['elapsed_sec'] / 60:.1f}분"
        )

        if val_obj < best_val:
            best_val = val_obj
            bad_epochs = 0
            _save(out_dir / "best.pt", model, encoder, config, epoch=epoch, val=val)
            log(f"  -> best 갱신 (val objective {val_obj:.4f})")
        else:
            bad_epochs += 1
        _save(
            out_dir / "last.pt",
            model,
            encoder,
            config,
            epoch=epoch,
            best_val=best_val,
            bad_epochs=bad_epochs,
            history=history,
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
        )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if bad_epochs >= config.early_stop_patience:
            log(f"조기 종료: {bad_epochs} epoch 연속 val 개선 없음")
            break

    # 최종 평가 (best)
    best, _ = DualHeadResNet.from_checkpoint(out_dir / "best.pt", map_location=device)
    best = best.to(device)
    final = {k: evaluate(best, ld, device, amp_dtype) for k, ld in eval_loaders.items()}
    for k, v in final.items():
        log(
            f"[best/{k}] p {v['policy_loss']:.4f} top1 {100 * v['top1']:.2f}% top5 {100 * v['top5']:.2f}% "
            f"v_mse {v['value_mse']:.4f} sign {100 * v['value_sign_acc']:.2f}% (n={v['samples']:,})"
        )
    (out_dir / "final_eval.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    tb.close() if hasattr(tb, "close") else None
    return final


def evaluate_checkpoint(path: Path, config: SLInitConfig) -> dict[str, Any]:
    device = resolve_device(config.device)
    amp_dtype = resolve_amp_dtype(device, config.amp)
    model, ckpt = DualHeadResNet.from_checkpoint(path, map_location=device)
    model = model.to(device)
    encoder = ZeroStateEncoder.from_config(ckpt.get("encoder_config"))
    pin = device.type == "cuda"
    out = {}
    for name, ds in _eval_datasets(config, encoder).items():
        out[name] = evaluate(model, _loader(ds, config, shuffle=False, pin=pin), device, amp_dtype)
    print(json.dumps(out, indent=2))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="기보 SL로 AlphaGo Zero DualHeadResNet 초기화")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None, help="모델 가중치만 불러와 새로 학습")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--eval", type=Path, default=None, help="체크포인트 평가만 수행")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    config = SLInitConfig.from_file(args.config) if args.config.exists() else SLInitConfig()
    if args.resume is not None:
        config.resume = args.resume
    if args.init_from is not None:
        config.init_from = args.init_from
    if args.lr is not None:
        config.lr = args.lr
    if args.warmup_steps is not None:
        config.warmup_steps = args.warmup_steps
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.max_train_samples is not None:
        config.max_train_samples = args.max_train_samples
    if args.max_eval_samples is not None:
        config.max_eval_samples = args.max_eval_samples
    if args.output_dir is not None:
        config.output_dir = args.output_dir

    if args.eval is not None:
        evaluate_checkpoint(args.eval, config)
    else:
        train(config)


if __name__ == "__main__":
    main()
