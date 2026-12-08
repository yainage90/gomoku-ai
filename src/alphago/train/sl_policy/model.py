"""15x15 렌주 SL/RL 공용 ResNet 정책 네트워크."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.env.renju import BOARD_SIZE, NUM_CELLS


class ResidualBlock(nn.Module):
    """3x3 Conv-BN-ReLU-Conv-BN + Skip Connection 잔차 블록."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + x, inplace=True)


class PolicyNetwork(nn.Module):
    """15x15 보드 상태 텐서 `[B, C, 15, 15]`에서 225개 착수 로짓 `[B, 225]`를 출력하는 정책 네트워크."""

    def __init__(
        self,
        in_channels: int = 9,
        channels: int = 128,
        num_blocks: int = 8,
        policy_head_channels: int = 2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.policy_head_channels = policy_head_channels

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(channels) for _ in range(num_blocks)))
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, policy_head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(policy_head_channels),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(policy_head_channels * BOARD_SIZE * BOARD_SIZE, NUM_CELLS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        h = self.policy_head(h)
        return h

    @torch.inference_mode()
    def predict_probs(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """로짓에 선택적 합법수 마스킹을 적용해 착수 확률 분포 `[B, 225]`를 반환합니다."""
        logits = self.forward(x)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask.bool(), float("-inf"))
        probs = F.softmax(logits, dim=-1)
        return probs

    @property
    def config(self) -> dict[str, int]:
        return {
            "in_channels": self.in_channels,
            "channels": self.channels,
            "num_blocks": self.num_blocks,
            "policy_head_channels": self.policy_head_channels,
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["PolicyNetwork", dict[str, Any]]:
        """저장된 SL/RL 체크포인트에서 모델과 메타데이터를 복원합니다."""
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        model_cfg = ckpt["model_config"]
        model = cls(
            in_channels=model_cfg["in_channels"],
            channels=model_cfg["channels"],
            num_blocks=model_cfg["num_blocks"],
            policy_head_channels=model_cfg.get("policy_head_channels", 2),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        return model, ckpt
