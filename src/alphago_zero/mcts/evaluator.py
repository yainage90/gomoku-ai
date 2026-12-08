"""AlphaGo Zero 단일 Dual-Head 신경망 평가기 (단일 및 배치 GPU 추론 지원)."""

from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.alphago_zero.features import ZeroStateEncoder
from src.alphago_zero.mcts.config import ZeroMCTSConfig
from src.alphago_zero.model import DualHeadResNet
from src.common.utils import resolve_amp_dtype, resolve_device
from src.env.renju import BOARD_SIZE, EMPTY, NUM_CELLS, RenjuEnv


def terminal_value(env: RenjuEnv) -> float:
    """종료 상태 `env`의 가치를 `env.current_player` 시점 스칼라 `{-1.0, 0.0, +1.0}`로 반환합니다."""
    if env.winner == EMPTY:
        return 0.0
    return 1.0 if env.winner == env.current_player else -1.0


class DualHeadEvaluator:
    """`DualHeadResNet`으로 단일 상태 및 배치 상태를 평가하는 AlphaGo Zero 평가기."""

    def __init__(
        self,
        model: DualHeadResNet,
        encoder: ZeroStateEncoder,
        *,
        device: torch.device | str = "cpu",
        amp: bool = True,
        policy_temperature: float = 1.0,
        channels_last: bool = True,
        compile_model: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.amp_dtype = resolve_amp_dtype(self.device, amp)
        self.policy_temperature = float(policy_temperature)
        self.model = model.to(self.device).eval()
        self.encoder = encoder

        self.use_channels_last = bool(channels_last and self.device.type == "cuda")
        if self.use_channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)

        self._infer_model: torch.nn.Module = self.model
        self.is_compiled = False
        if compile_model and self.device.type == "cuda" and hasattr(torch, "compile"):
            try:
                self._infer_model = torch.compile(
                    self.model, mode="default", dynamic=True
                )
                self.is_compiled = True
            except Exception:
                self._infer_model = self.model
                self.is_compiled = False

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        amp: bool = True,
        policy_temperature: float = 1.0,
        channels_last: bool = True,
        compile_model: bool = True,
    ) -> "DualHeadEvaluator":
        dev = resolve_device(device)
        model, ckpt = DualHeadResNet.from_checkpoint(checkpoint_path, map_location=dev)
        encoder = ZeroStateEncoder.from_config(ckpt.get("encoder_config"))
        return cls(
            model=model,
            encoder=encoder,
            device=dev,
            amp=amp,
            policy_temperature=policy_temperature,
            channels_last=channels_last,
            compile_model=compile_model,
        )

    @classmethod
    def from_config(cls, cfg: ZeroMCTSConfig) -> "DualHeadEvaluator":
        return cls.from_checkpoint(
            cfg.checkpoint,
            device=cfg.device,
            amp=cfg.amp,
            policy_temperature=cfg.policy_temperature,
        )

    def _autocast_ctx(self):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    @torch.inference_mode()
    def evaluate_single(
        self,
        env: RenjuEnv,
        legal_mask: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """단일 상태의 합법수 사전 확률 `float32[225]`과 가치 `[-1, 1]`을 반환합니다."""
        if env.done:
            return np.zeros(NUM_CELLS, dtype=np.float32), terminal_value(env)
        if not np.any(legal_mask):
            return np.zeros(NUM_CELLS, dtype=np.float32), 0.0

        state_np = self.encoder.encode_env(env, dtype=np.float32, legal_mask=legal_mask)
        x = torch.from_numpy(state_np).unsqueeze(0).to(self.device, non_blocking=False)
        if self.use_channels_last:
            x = x.to(memory_format=torch.channels_last)
        with self._autocast_ctx():
            logits, value = self._infer_model(x)

        logits = logits.squeeze(0).float()
        if self.policy_temperature != 1.0:
            logits = logits / self.policy_temperature
        mask_t = torch.from_numpy(legal_mask).to(self.device)
        logits = logits.masked_fill(~mask_t, float("-inf"))
        probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float32, copy=False)
        return probs, float(value.item())

    @torch.inference_mode()
    def evaluate_batch(
        self,
        envs: Sequence[RenjuEnv],
        legal_masks: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """다수 상태의 합법수 사전 확률 `float32[B, 225]`과 가치 `float32[B]`를 1회 배치 추론으로 반환합니다."""
        batch_size = len(envs)
        if batch_size == 0:
            return (
                np.empty((0, NUM_CELLS), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        states_np = np.empty(
            (batch_size, self.encoder.num_channels, BOARD_SIZE, BOARD_SIZE),
            dtype=np.float32,
        )
        masks_np = np.empty((batch_size, NUM_CELLS), dtype=np.bool_)
        has_legal = np.empty(batch_size, dtype=np.bool_)

        for i, (env, mask) in enumerate(zip(envs, legal_masks)):
            states_np[i] = self.encoder.encode_env(env, dtype=np.float32, legal_mask=mask)
            masks_np[i] = mask
            has_legal[i] = bool(np.any(mask))

        x = torch.from_numpy(states_np).to(self.device, non_blocking=False)
        if self.use_channels_last:
            x = x.to(memory_format=torch.channels_last)
        with self._autocast_ctx():
            logits, values = self._infer_model(x)

        logits = logits.float()
        if self.policy_temperature != 1.0:
            logits = logits / self.policy_temperature

        mask_t = torch.from_numpy(masks_np).to(self.device)
        # 합법수가 없는 행에서 softmax(-inf) -> NaN이 발생하지 않도록 방어
        if not bool(np.all(has_legal)):
            safe_mask = mask_t.clone()
            empty_rows = torch.from_numpy(~has_legal).to(self.device)
            safe_mask[empty_rows, 0] = True
            logits = logits.masked_fill(~safe_mask, float("-inf"))
            probs_t = F.softmax(logits, dim=-1)
            probs_t[empty_rows] = 0.0
        else:
            logits = logits.masked_fill(~mask_t, float("-inf"))
            probs_t = F.softmax(logits, dim=-1)

        probs_np = probs_t.cpu().numpy().astype(np.float32, copy=False)
        values_np = values.float().cpu().numpy().astype(np.float32, copy=False)
        return probs_np, values_np
