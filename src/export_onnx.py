"""학습된 AlphaGo 1 / AlphaGo Zero PyTorch 체크포인트를 ONNX 형식으로 내보내는 CLI 및 유틸리티.

지원 모델:
    - AlphaGo Zero (`DualHeadResNet`): 입력 `board [B, C, 15, 15]` -> `policy_logits [B, 225]`, `value [B]`
    - AlphaGo 1 SL/RL Policy (`PolicyNetwork`): 입력 `board [B, C, 15, 15]` -> `policy_logits [B, 225]`
    - AlphaGo 1 Rollout Policy (`RolloutPolicyNetwork`): 입력 `board [B, C, 15, 15]` -> `policy_logits [B, 225]`
    - AlphaGo 1 Value Network (`ValueNetwork`): 입력 `board [B, C, 15, 15]` -> `value [B]`

사용 예시:
    # AlphaGo Zero best 체크포인트를 기본 경로(exports/onnx/alphago_zero.onnx)로 내보내기
    uv run python -m src.export_onnx

    # 특정 체크포인트를 지정 경로로 내보내기 (메타데이터 JSON 포함)
    uv run python -m src.export_onnx --checkpoint checkpoints/alphago_zero/best.pt --output exports/onnx/zero.onnx --metadata-json

    # 학습된 모든 기본 모델 일괄 내보내기
    uv run python -m src.export_onnx --all --output-dir exports/onnx
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.alphago.train.roll_policy.model import RolloutPolicyNetwork
from src.alphago.train.sl_policy.model import PolicyNetwork
from src.alphago.train.value_network.model import ValueNetwork
from src.alphago_zero.model import DualHeadResNet
from src.env.renju import BOARD_SIZE

ModelType = Literal["alphago_zero", "policy", "rollout", "value"]

DEFAULT_CHECKPOINT_PATH = Path("checkpoints/alphago_zero/best.pt")
DEFAULT_OUTPUT_DIR = Path("exports/onnx")

DEFAULT_EXPORT_TARGETS: dict[str, tuple[Path, ModelType]] = {
    "alphago_zero": (Path("checkpoints/alphago_zero/best.pt"), "alphago_zero"),
    "alphago_sl_policy": (Path("checkpoints/alphago/sl_policy/best.pt"), "policy"),
    "alphago_rl_policy": (Path("checkpoints/alphago/rl_policy/best.pt"), "policy"),
    "alphago_roll_policy": (Path("checkpoints/alphago/roll_policy/best.pt"), "rollout"),
    "alphago_value_network": (Path("checkpoints/alphago/value_network/best.pt"), "value"),
}

_MODEL_TYPE_ALIASES: dict[str, ModelType] = {
    "alphago_zero": "alphago_zero",
    "alphago-zero": "alphago_zero",
    "zero": "alphago_zero",
    "policy": "policy",
    "sl_policy": "policy",
    "rl_policy": "policy",
    "rollout": "rollout",
    "roll_policy": "rollout",
    "value": "value",
    "value_network": "value",
}

_META_PROGRESS_KEYS = (
    "iteration",
    "epoch",
    "total_games",
    "total_positions",
    "total_steps",
    "best_win_rate",
    "best_val_loss",
    "best_val_top1",
    "best_val_mse",
    "best_val_sign_acc",
)


class _DualHeadWithProbs(nn.Module):
    """DualHeadResNet 출력에 `softmax(policy_logits)` 확률을 추가하는 ONNX 래퍼."""

    def __init__(self, base: DualHeadResNet) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        policy_logits, value = self.base(x)
        policy_probs = F.softmax(policy_logits, dim=-1)
        return policy_logits, value, policy_probs


class _PolicyWithProbs(nn.Module):
    """Policy/Rollout 출력에 `softmax(policy_logits)` 확률을 추가하는 ONNX 래퍼."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        policy_logits = self.base(x)
        policy_probs = F.softmax(policy_logits, dim=-1)
        return policy_logits, policy_probs


@dataclass(frozen=True)
class ExportResult:
    """단일 ONNX 내보내기 및 검증 결과."""

    checkpoint_path: Path
    output_path: Path
    model_type: ModelType
    architecture: str
    in_channels: int
    input_name: str
    output_names: list[str]
    opset_version: int
    file_size_bytes: int
    verified: bool
    verify_backend: str | None
    max_abs_diffs: dict[str, float]
    metadata_path: Path | None = None


def normalize_model_type(value: str) -> ModelType | Literal["auto"]:
    """사용자 입력 모델 유형 문자열을 정규화합니다."""
    key = value.strip().lower()
    if key == "auto":
        return "auto"
    if key not in _MODEL_TYPE_ALIASES:
        supported = ", ".join(["auto", *sorted(set(_MODEL_TYPE_ALIASES.values()))])
        raise ValueError(f"지원하지 않는 model_type입니다: {value!r} (가능: {supported})")
    return _MODEL_TYPE_ALIASES[key]


def detect_model_type(ckpt: dict[str, Any]) -> ModelType:
    """체크포인트의 `model_config` 및 `model_state_dict` 키로 모델 아키텍처를 판별합니다."""
    model_cfg = ckpt.get("model_config")
    state_dict = ckpt.get("model_state_dict")
    if not isinstance(model_cfg, dict) or not isinstance(state_dict, dict):
        raise ValueError("체크포인트에 'model_config' 또는 'model_state_dict'가 없습니다.")

    if "num_layers" in model_cfg or any(k.startswith("features.") for k in state_dict):
        return "rollout"
    if "policy_head_channels" in model_cfg and "value_head_channels" in model_cfg:
        return "alphago_zero"
    if "policy_head_channels" in model_cfg or any(k.startswith("policy_head.") for k in state_dict):
        return "policy"
    if "value_head_channels" in model_cfg or any(k.startswith("value_head.") for k in state_dict):
        return "value"

    raise ValueError(f"체크포인트에서 모델 유형을 자동 판별할 수 없습니다: model_config={model_cfg!r}")


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    model_type: str = "auto",
) -> tuple[nn.Module, ModelType, dict[str, Any]]:
    """체크포인트에서 PyTorch 모델을 복원해 CPU eval 모드로 반환합니다."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"체크포인트 파일을 찾을 수 없습니다: {path}")

    resolved_type = normalize_model_type(model_type)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if resolved_type == "auto":
        resolved_type = detect_model_type(ckpt)

    if resolved_type == "alphago_zero":
        model, ckpt = DualHeadResNet.from_checkpoint(path, map_location="cpu")
    elif resolved_type == "policy":
        model, ckpt = PolicyNetwork.from_checkpoint(path, map_location="cpu")
    elif resolved_type == "rollout":
        model, ckpt = RolloutPolicyNetwork.from_checkpoint(path, map_location="cpu")
    elif resolved_type == "value":
        model, ckpt = ValueNetwork.from_checkpoint(path, map_location="cpu")
    else:
        raise ValueError(f"지원하지 않는 모델 유형입니다: {resolved_type!r}")

    model = model.to(dtype=torch.float32, device="cpu").eval()
    model.requires_grad_(False)
    return model, resolved_type, ckpt


def _build_export_module(
    model: nn.Module,
    model_type: ModelType,
    *,
    include_probs: bool,
) -> tuple[nn.Module, list[str]]:
    if model_type == "alphago_zero":
        if include_probs:
            assert isinstance(model, DualHeadResNet)
            return _DualHeadWithProbs(model).eval(), ["policy_logits", "value", "policy_probs"]
        return model, ["policy_logits", "value"]

    if model_type in ("policy", "rollout"):
        if include_probs:
            return _PolicyWithProbs(model).eval(), ["policy_logits", "policy_probs"]
        return model, ["policy_logits"]

    if model_type == "value":
        return model, ["value"]

    raise ValueError(f"지원하지 않는 모델 유형입니다: {model_type!r}")


def _extract_metadata(
    ckpt: dict[str, Any],
    *,
    checkpoint_path: Path,
    model_type: ModelType,
    architecture: str,
    in_channels: int,
    input_name: str,
    output_names: list[str],
    static_batch: int | None,
    include_probs: bool,
) -> dict[str, Any]:
    progress: dict[str, Any] = {}
    for key in _META_PROGRESS_KEYS:
        if key in ckpt and ckpt[key] is not None:
            val = ckpt[key]
            progress[key] = float(val) if isinstance(val, (np.floating, float)) else int(val) if isinstance(val, (np.integer, int)) else val

    return {
        "model_type": model_type,
        "architecture": architecture,
        "source_checkpoint": str(checkpoint_path),
        "board_size": BOARD_SIZE,
        "in_channels": int(in_channels),
        "input_name": input_name,
        "input_shape": [static_batch if static_batch is not None else "batch", int(in_channels), BOARD_SIZE, BOARD_SIZE],
        "output_names": output_names,
        "include_probs": include_probs,
        "model_config": ckpt.get("model_config", {}),
        "encoder_config": ckpt.get("encoder_config", {}),
        "training_progress": progress,
    }


def _attach_onnx_metadata(onnx_model: onnx.ModelProto, metadata: dict[str, Any]) -> None:
    existing = {prop.key: prop for prop in onnx_model.metadata_props}
    flat_props = {
        "model_type": str(metadata["model_type"]),
        "architecture": str(metadata["architecture"]),
        "source_checkpoint": str(metadata["source_checkpoint"]),
        "board_size": str(metadata["board_size"]),
        "in_channels": str(metadata["in_channels"]),
        "input_name": str(metadata["input_name"]),
        "output_names": json.dumps(metadata["output_names"]),
        "include_probs": json.dumps(metadata["include_probs"]),
        "model_config": json.dumps(metadata["model_config"], ensure_ascii=False),
        "encoder_config": json.dumps(metadata["encoder_config"], ensure_ascii=False),
        "training_progress": json.dumps(metadata["training_progress"], ensure_ascii=False),
    }
    for key, val in flat_props.items():
        if key in existing:
            existing[key].value = val
        else:
            onnx_model.metadata_props.add(key=key, value=val)


def _run_onnx_outputs(
    onnx_path: Path,
    input_name: str,
    input_array: np.ndarray,
) -> tuple[str, list[np.ndarray]]:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        outputs = sess.run(None, {input_name: input_array})
        return "onnxruntime", [np.asarray(o) for o in outputs]
    except ImportError:
        sess = ReferenceEvaluator(str(onnx_path))
        outputs = sess.run(None, {input_name: input_array})
        return "onnx.reference.ReferenceEvaluator", [np.asarray(o) for o in outputs]


def verify_onnx_export(
    export_module: nn.Module,
    onnx_path: Path,
    *,
    in_channels: int,
    input_name: str,
    output_names: list[str],
    static_batch: int | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    seed: int = 0,
) -> tuple[str, dict[str, float]]:
    """PyTorch 원본 출력과 ONNX 추론 출력 간의 수치 일치를 검증합니다."""
    batch_sizes = [static_batch] if static_batch is not None else [1, 4]
    rng = np.random.default_rng(seed)
    max_diffs: dict[str, float] = {name: 0.0 for name in output_names}
    backend_used = ""

    for batch_size in batch_sizes:
        x_np = rng.standard_normal((batch_size, in_channels, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        x_t = torch.from_numpy(x_np)
        with torch.inference_mode():
            pt_out = export_module(x_t)
        pt_list = list(pt_out) if isinstance(pt_out, tuple) else [pt_out]

        backend_used, onnx_list = _run_onnx_outputs(onnx_path, input_name, x_np)
        if len(pt_list) != len(onnx_list) or len(onnx_list) != len(output_names):
            raise RuntimeError(
                f"출력 텐서 개수가 일치하지 않습니다: pytorch={len(pt_list)}, onnx={len(onnx_list)}, expected={len(output_names)}"
            )

        for name, pt_tensor, onnx_arr in zip(output_names, pt_list, onnx_list):
            pt_arr = pt_tensor.detach().cpu().numpy()
            if pt_arr.shape != onnx_arr.shape:
                raise AssertionError(
                    f"출력 '{name}' shape 불일치 (batch={batch_size}): pytorch={pt_arr.shape}, onnx={onnx_arr.shape}"
                )
            diff = float(np.max(np.abs(pt_arr - onnx_arr))) if pt_arr.size > 0 else 0.0
            max_diffs[name] = max(max_diffs[name], diff)
            if not np.allclose(pt_arr, onnx_arr, rtol=rtol, atol=atol):
                raise AssertionError(
                    f"출력 '{name}' 수치 오차 초과 (batch={batch_size}): max_abs_diff={diff:.3e} > atol={atol:.3e}"
                )

    return backend_used, max_diffs


def _resolve_default_output_path(checkpoint_path: Path, output_dir: Path) -> Path:
    stem = checkpoint_path.stem
    parent_name = checkpoint_path.parent.name
    if stem in {"best", "last"} and parent_name:
        filename = f"{parent_name}_{stem}.onnx"
    else:
        filename = f"{stem}.onnx"
    return output_dir / filename


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    model_type: str = "auto",
    opset_version: int | None = None,
    static_batch: int | None = None,
    include_probs: bool = False,
    legacy_exporter: bool = False,
    verify: bool = True,
    write_metadata_json: bool = False,
    verbose: bool = False,
) -> ExportResult:
    """단일 PyTorch 체크포인트를 ONNX 파일로 내보내고 검증합니다."""
    if static_batch is not None and static_batch < 1:
        raise ValueError(f"static_batch는 1 이상이어야 합니다: {static_batch}")

    ckpt_path = Path(checkpoint_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_model, resolved_type, ckpt = load_model_from_checkpoint(ckpt_path, model_type=model_type)
    in_channels = int(getattr(base_model, "in_channels"))
    architecture = type(base_model).__name__
    export_module, output_names = _build_export_module(
        base_model,
        resolved_type,
        include_probs=include_probs,
    )

    input_name = "board"
    # dynamic batch에서는 batch>=2 더미 입력을 써야 torch.export의 0/1 차원 특수화를 피할 수 있습니다.
    dummy_batch = static_batch if static_batch is not None else 2
    dummy_input = torch.zeros((dummy_batch, in_channels, BOARD_SIZE, BOARD_SIZE), dtype=torch.float32)

    if legacy_exporter:
        dynamic_axes: dict[str, dict[int, str]] | None = None
        if static_batch is None:
            dynamic_axes = {input_name: {0: "batch"}}
            for out_name in output_names:
                dynamic_axes[out_name] = {0: "batch"}
        torch.onnx.export(
            export_module,
            (dummy_input,),
            str(out_path),
            dynamo=False,
            opset_version=opset_version or 18,
            input_names=[input_name],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            verbose=verbose,
        )
    else:
        dynamic_shapes = (
            None
            if static_batch is not None
            else {"x": {0: torch.export.Dim("batch", min=1)}}
        )
        export_kwargs: dict[str, Any] = {
            "input_names": [input_name],
            "output_names": output_names,
            "dynamic_shapes": dynamic_shapes,
            "dynamo": True,
            "external_data": False,
            "verbose": verbose,
        }
        if opset_version is not None:
            export_kwargs["opset_version"] = opset_version
        torch.onnx.export(export_module, (dummy_input,), str(out_path), **export_kwargs)

    metadata = _extract_metadata(
        ckpt,
        checkpoint_path=ckpt_path,
        model_type=resolved_type,
        architecture=architecture,
        in_channels=in_channels,
        input_name=input_name,
        output_names=output_names,
        static_batch=static_batch,
        include_probs=include_probs,
    )

    onnx_model = onnx.load(str(out_path))
    _attach_onnx_metadata(onnx_model, metadata)
    onnx.save(onnx_model, str(out_path))
    onnx.checker.check_model(str(out_path), full_check=True)

    detected_opset = max((imp.version for imp in onnx_model.opset_import if imp.domain in ("", "ai.onnx")), default=0)
    metadata["opset_version"] = int(detected_opset)

    metadata_path: Path | None = None
    if write_metadata_json:
        metadata_path = out_path.with_suffix(".metadata.json")
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    verify_backend: str | None = None
    max_abs_diffs: dict[str, float] = {}
    if verify:
        verify_backend, max_abs_diffs = verify_onnx_export(
            export_module,
            out_path,
            in_channels=in_channels,
            input_name=input_name,
            output_names=output_names,
            static_batch=static_batch,
        )

    return ExportResult(
        checkpoint_path=ckpt_path,
        output_path=out_path,
        model_type=resolved_type,
        architecture=architecture,
        in_channels=in_channels,
        input_name=input_name,
        output_names=output_names,
        opset_version=int(detected_opset),
        file_size_bytes=out_path.stat().st_size,
        verified=verify,
        verify_backend=verify_backend,
        max_abs_diffs=max_abs_diffs,
        metadata_path=metadata_path,
    )


def export_all_checkpoints(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    *,
    targets: dict[str, tuple[Path, ModelType]] | None = None,
    opset_version: int | None = None,
    static_batch: int | None = None,
    include_probs: bool = False,
    legacy_exporter: bool = False,
    verify: bool = True,
    write_metadata_json: bool = False,
    verbose: bool = False,
) -> list[ExportResult]:
    """프로젝트 내 학습된 기본 체크포인트들을 일괄 ONNX로 내보냅니다."""
    out_dir = Path(output_dir)
    selected_targets = targets or DEFAULT_EXPORT_TARGETS
    results: list[ExportResult] = []

    for name, (ckpt_path, mtype) in selected_targets.items():
        if not ckpt_path.is_file():
            print(f"[건너뜀] 체크포인트 없음: {ckpt_path}")
            continue
        res = export_checkpoint_to_onnx(
            ckpt_path,
            out_dir / f"{name}.onnx",
            model_type=mtype,
            opset_version=opset_version,
            static_batch=static_batch,
            include_probs=include_probs,
            legacy_exporter=legacy_exporter,
            verify=verify,
            write_metadata_json=write_metadata_json,
            verbose=verbose,
        )
        results.append(res)

    if not results:
        raise FileNotFoundError("내보낼 수 있는 체크포인트 파일이 하나도 없습니다.")
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="학습된 AlphaGo / AlphaGo Zero 모델 ONNX 내보내기")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help=f"내보낼 PyTorch 체크포인트 경로 (기본: {DEFAULT_CHECKPOINT_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="출력 ONNX 파일 경로 (미지정 시 --output-dir 아래 자동 생성)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"--output 미지정 또는 --all 사용 시 출력 디렉터리 (기본: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="기본 학습 체크포인트(AlphaGo Zero + AlphaGo 1 SL/RL/Rollout/Value) 일괄 내보내기",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="auto",
        help="모델 유형 지정 (auto | alphago-zero | policy | rollout | value)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=None,
        help="ONNX opset 버전 (미지정 시 PyTorch 기본 opset 사용)",
    )
    parser.add_argument(
        "--static-batch",
        type=int,
        default=None,
        help="고정 배치 크기로 내보내기 (미지정 시 동적 batch 차원 사용)",
    )
    parser.add_argument(
        "--include-probs",
        action="store_true",
        help="정책 모델 출력에 softmax 확률(policy_probs)을 함께 포함",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="TorchScript 기반 레거시 ONNX exporter(dynamo=False) 사용",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="내보낸 후 PyTorch vs ONNX 수치 일치 검증 생략",
    )
    parser.add_argument(
        "--metadata-json",
        action="store_true",
        help="모델 입출력 스펙 및 encoder_config를 담은 .metadata.json 파일도 함께 저장",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="PyTorch ONNX exporter 상세 로그 출력",
    )
    return parser


def _format_result_line(res: ExportResult) -> str:
    size_mb = res.file_size_bytes / (1024 * 1024)
    outputs = ", ".join(res.output_names)
    line = (
        f"[완료] {res.checkpoint_path} -> {res.output_path} "
        f"({res.architecture}, in_ch={res.in_channels}, opset={res.opset_version}, "
        f"outputs=[{outputs}], {size_mb:.2f} MB)"
    )
    if res.verified and res.max_abs_diffs:
        diffs = ", ".join(f"{k}={v:.2e}" for k, v in res.max_abs_diffs.items())
        line += f" | verify({res.verify_backend}): {diffs}"
    if res.metadata_path is not None:
        line += f" | meta={res.metadata_path}"
    return line


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.all:
        results = export_all_checkpoints(
            output_dir=args.output_dir,
            opset_version=args.opset,
            static_batch=args.static_batch,
            include_probs=args.include_probs,
            legacy_exporter=args.legacy,
            verify=not args.no_verify,
            write_metadata_json=args.metadata_json,
            verbose=args.verbose,
        )
    else:
        output_path = args.output or _resolve_default_output_path(args.checkpoint, args.output_dir)
        results = [
            export_checkpoint_to_onnx(
                args.checkpoint,
                output_path,
                model_type=args.model_type,
                opset_version=args.opset,
                static_batch=args.static_batch,
                include_probs=args.include_probs,
                legacy_exporter=args.legacy,
                verify=not args.no_verify,
                write_metadata_json=args.metadata_json,
                verbose=args.verbose,
            )
        ]

    for res in results:
        print(_format_result_line(res))


if __name__ == "__main__":
    main()
