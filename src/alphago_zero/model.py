"""AlphaGo Zero 단일 Dual-Head ResNet (`f_theta(s) -> (policy_logits, value)`)."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.env.renju import BOARD_SIZE, NUM_CELLS


class ZeroResidualBlock(nn.Module):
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


class DualHeadResNet(nn.Module):
    """15x15 보드 상태 텐서 `[B, C, 15, 15]`에서 정책 로짓 `[B, 225]`과 가치 `[-1, 1]` `[B]`를 동시 출력합니다."""

    def __init__(
        self,
        in_channels: int = 4,
        channels: int = 128,
        num_blocks: int = 10,
        policy_head_channels: int = 2,
        value_head_channels: int = 1,
        value_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.policy_head_channels = policy_head_channels
        self.value_head_channels = value_head_channels
        self.value_hidden_dim = value_hidden_dim

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*(ZeroResidualBlock(channels) for _ in range(num_blocks)))

        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, policy_head_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(policy_head_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(policy_head_channels, 1, kernel_size=1),
            nn.Flatten(),
        )

        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, value_head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(value_head_channels),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(value_head_channels * 2, value_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(value_hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """정책 로짓 `[B, 225]`과 현재 차례 기준 가치 `[B]`를 반환합니다."""
        h = self.stem(x)
        h = self.blocks(h)
        policy_logits = self.policy_head(h)
        vh = self.value_conv(h)
        vh_mean = vh.mean(dim=(-2, -1))
        vh_max = vh.amax(dim=(-2, -1))
        value = self.value_fc(torch.cat([vh_mean, vh_max], dim=-1)).squeeze(-1)
        return policy_logits, value

    @torch.inference_mode()
    def predict(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        *,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """선택적 합법수 마스킹이 적용된 정책 확률 `[B, 225]`과 가치 `[B]`를 반환합니다."""
        policy_logits, value = self.forward(x)
        if temperature != 1.0:
            policy_logits = policy_logits / temperature
        if legal_mask is not None:
            policy_logits = policy_logits.masked_fill(~legal_mask.bool(), float("-inf"))
        probs = F.softmax(policy_logits, dim=-1)
        return probs, value

    @property
    def config(self) -> dict[str, int]:
        return {
            "in_channels": self.in_channels,
            "channels": self.channels,
            "num_blocks": self.num_blocks,
            "policy_head_channels": self.policy_head_channels,
            "value_head_channels": self.value_head_channels,
            "value_hidden_dim": self.value_hidden_dim,
        }

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["DualHeadResNet", dict[str, Any]]:
        """저장된 AlphaGo Zero 체크포인트에서 모델과 메타데이터를 복원합니다."""
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        model_cfg = ckpt["model_config"]
        model = cls(
            in_channels=int(model_cfg["in_channels"]),
            channels=int(model_cfg["channels"]),
            num_blocks=int(model_cfg["num_blocks"]),
            policy_head_channels=int(model_cfg.get("policy_head_channels", 2)),
            value_head_channels=int(model_cfg.get("value_head_channels", 1)),
            value_hidden_dim=int(model_cfg.get("value_hidden_dim", 256)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        return model, ckpt
