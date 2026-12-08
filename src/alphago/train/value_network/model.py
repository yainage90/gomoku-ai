"""15x15 렌주 Value Network (ResNet 백본 + 스칼라 승률 [-1, 1] 헤드)."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.alphago.train.sl_policy.model import ResidualBlock
from src.env.renju import BOARD_SIZE


class ValueNetwork(nn.Module):
    """15x15 보드 상태 텐서 `[B, C, 15, 15]`에서 현재 차례 플레이어 기준 승률 `[-1, 1]`을 출력합니다."""

    def __init__(
        self,
        in_channels: int = 9,
        channels: int = 128,
        num_blocks: int = 8,
        value_head_channels: int = 1,
        value_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.value_head_channels = value_head_channels
        self.value_hidden_dim = value_hidden_dim

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(channels) for _ in range(num_blocks)))
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, value_head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(value_head_channels),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(value_head_channels * BOARD_SIZE * BOARD_SIZE, value_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(value_hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        v = self.value_head(h)
        return v.squeeze(-1)

    @torch.inference_mode()
    def predict_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def load_trunk_from_policy(
        self,
        policy_checkpoint: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> int:
        """SL/RL PolicyNetwork 체크포인트에서 호환되는 stem/blocks 가중치를 전이합니다."""
        ckpt = torch.load(policy_checkpoint, map_location=map_location, weights_only=False)
        src_state = ckpt["model_state_dict"]
        dst_state = self.state_dict()
        loaded = 0
        for k, v in src_state.items():
            if (k.startswith("stem.") or k.startswith("blocks.")) and k in dst_state and dst_state[k].shape == v.shape:
                dst_state[k] = v
                loaded += 1
        self.load_state_dict(dst_state)
        return loaded

    @property
    def config(self) -> dict[str, int]:
        return {
            "in_channels": self.in_channels,
            "channels": self.channels,
            "num_blocks": self.num_blocks,
            "value_head_channels": self.value_head_channels,
            "value_hidden_dim": self.value_hidden_dim,
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["ValueNetwork", dict[str, Any]]:
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        model_cfg = ckpt["model_config"]
        model = cls(
            in_channels=model_cfg["in_channels"],
            channels=model_cfg["channels"],
            num_blocks=model_cfg["num_blocks"],
            value_head_channels=model_cfg.get("value_head_channels", 1),
            value_hidden_dim=model_cfg.get("value_hidden_dim", 256),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        return model, ckpt
