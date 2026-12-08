"""AlphaGo 1 스타일 MCTS 설정 데이터클래스 및 YAML 로더."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MCTS_CONFIG_PATH = Path(__file__).with_name("config.yaml")

_PATH_FIELDS = {"policy_checkpoint", "value_checkpoint", "rollout_checkpoint"}


@dataclass
class MCTSConfig:
    """AlphaGo 1 MCTS 탐색 및 신경망 평가 하이퍼파라미터."""

    # 체크포인트 경로
    policy_checkpoint: Path = Path("checkpoints/alphago/sl_policy/best.pt")
    value_checkpoint: Path | None = Path("checkpoints/alphago/value_network/best.pt")
    rollout_checkpoint: Path | None = Path("checkpoints/alphago/roll_policy/best.pt")

    # 탐색 예산
    num_simulations: int = 400
    time_limit: float | None = None

    # AlphaGo 1 핵심 하이퍼파라미터
    c_puct: float = 1.5
    mixing_lambda: float = 0.5
    policy_temperature: float = 1.0
    move_temperature: float = 0.0
    expand_threshold: int = 0

    # 롤아웃 설정
    rollout_temperature: float = 1.0
    max_rollout_steps: int = 225
    rollout_device: str = "cpu"

    # 루트 Dirichlet 노이즈 (0.0이면 비활성)
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.0

    # 실행 설정
    device: str = "auto"
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.num_simulations < 1 and (self.time_limit is None or self.time_limit <= 0):
            raise ValueError("num_simulations >= 1 또는 양수 time_limit 중 하나는 설정되어야 합니다.")
        if not (0.0 <= self.mixing_lambda <= 1.0):
            raise ValueError(f"mixing_lambda는 [0.0, 1.0] 범위여야 합니다: {self.mixing_lambda}")
        if self.c_puct < 0.0:
            raise ValueError(f"c_puct는 0 이상이어야 합니다: {self.c_puct}")
        if self.policy_temperature <= 0.0:
            raise ValueError(f"policy_temperature는 0보다 커야 합니다: {self.policy_temperature}")
        if self.move_temperature < 0.0:
            raise ValueError(f"move_temperature는 0 이상이어야 합니다: {self.move_temperature}")
        if self.rollout_temperature <= 0.0:
            raise ValueError(f"rollout_temperature는 0보다 커야 합니다: {self.rollout_temperature}")
        if self.mixing_lambda < 1.0 and self.value_checkpoint is None:
            raise ValueError("mixing_lambda < 1.0 일 때는 value_checkpoint가 필요합니다.")
        if self.mixing_lambda > 0.0 and self.rollout_checkpoint is None:
            raise ValueError("mixing_lambda > 0.0 일 때는 rollout_checkpoint가 필요합니다.")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MCTSConfig":
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - valid_fields
        if unknown:
            raise ValueError(f"알 수 없는 MCTS 설정 키가 포함되어 있습니다: {sorted(unknown)}")
        parsed: dict[str, Any] = {}
        for k, v in data.items():
            if k in _PATH_FIELDS and v is not None:
                parsed[k] = Path(v)
            else:
                parsed[k] = v
        return cls(**parsed)

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_MCTS_CONFIG_PATH) -> "MCTSConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"YAML 설정은 매핑(dict) 형식이어야 합니다: {path}")
        return cls.from_dict(raw)
