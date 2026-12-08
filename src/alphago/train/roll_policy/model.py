"""15x15 렌주 MCTS 고속 시뮬레이션용 초경량 Rollout 정책 네트워크."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.env.renju import NUM_CELLS


class RolloutPolicyNetwork(nn.Module):
    """소형 순수 합성곱(Fully-Convolutional) 기반 고속 롤아웃 정책 네트워크.

    입력 `[B, C, 15, 15]`에서 225개 착수 로짓 `[B, 225]`를 매우 빠르게 출력합니다.
    """

    def __init__(
        self,
        in_channels: int = 9,
        channels: int = 32,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers는 1 이상이어야 합니다: {num_layers}")
        self.in_channels = in_channels
        self.channels = channels
        self.num_layers = num_layers

        layers: list[nn.Module] = []
        c_in = in_channels
        for _ in range(num_layers):
            layers.append(nn.Conv2d(c_in, channels, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
            c_in = channels

        self.features = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels, 1, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        logits = self.head(h).flatten(1)
        return logits

    @torch.inference_mode()
    def predict_probs(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward(x)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask.bool(), float("-inf"))
        return F.softmax(logits, dim=-1)

    @property
    def config(self) -> dict[str, int]:
        return {
            "in_channels": self.in_channels,
            "channels": self.channels,
            "num_layers": self.num_layers,
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["RolloutPolicyNetwork", dict[str, Any]]:
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        model_cfg = ckpt["model_config"]
        model = cls(
            in_channels=model_cfg["in_channels"],
            channels=model_cfg["channels"],
            num_layers=model_cfg["num_layers"],
        )
        model.load_state_dict(ckpt["model_state_dict"])
        return model, ckpt
