"""AlphaGo Zero MCTS 설정 데이터클래스 및 YAML 로더."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ZERO_MCTS_CONFIG_PATH = Path(__file__).with_name("config.yaml")

_PATH_FIELDS = {"checkpoint"}


@dataclass
class ZeroMCTSConfig:
    """AlphaGo Zero MCTS 탐색 및 Dual-Head 신경망 평가 하이퍼파라미터."""

    # 체크포인트 경로
    checkpoint: Path = Path("checkpoints/alphago_zero/best.pt")

    # 탐색 예산
    num_simulations: int = 400
    time_limit: float | None = None

    # PUCT 및 온도 하이퍼파라미터
    c_puct: float = 1.5
    policy_temperature: float = 1.0
    move_temperature: float = 0.0

    # 루트 Dirichlet 탐색 노이즈 (대국 시 0.0, Self-Play 시 0.25 권장)
    dirichlet_alpha: float = 0.15
    dirichlet_epsilon: float = 0.0

    # 전술 규칙 (즉승 / 필수 방어 / 패배 확정 / VCF 연속 4 탐색)
    tactics: bool = True
    vcf_leaf_depth: int = 8
    vcf_leaf_budget: int = 300
    vcf_root_depth: int = 14
    vcf_root_budget: int = 20000
    vct_root_depth: int = 4       # VCT(4·열린 3 위협) 루트 전용 (말단은 비용상 미사용)
    vct_root_budget: int = 10000

    # 대국 전용 방어 필터: 선택한 수가 상대에게 VCF/VCT 필승을 내주면 안전한 차선 수로 교체.
    # 학습(Self-Play)에서는 사용하지 않음 — 모델이 실수에서 스스로 배울 기회를 보존.
    defense_filter: bool = False
    defense_vcf_depth: int = 14
    defense_vcf_budget: int = 20000
    defense_vct_depth: int = 6
    defense_vct_budget: int = 200000
    defense_top_k: int = 10       # 방문 수 상위 몇 개 후보까지 우선 안전성 검사
    defense_full_scan: bool = True  # 상위 후보가 모두 위험하면 나머지 합법수 전체 검사

    # 실행 설정
    device: str = "auto"
    amp: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.num_simulations < 1 and (self.time_limit is None or self.time_limit <= 0):
            raise ValueError("num_simulations >= 1 또는 양수 time_limit 중 하나는 설정되어야 합니다.")
        if self.c_puct < 0.0:
            raise ValueError(f"c_puct는 0 이상이어야 합니다: {self.c_puct}")
        if self.policy_temperature <= 0.0:
            raise ValueError(f"policy_temperature는 0보다 커야 합니다: {self.policy_temperature}")
        if self.move_temperature < 0.0:
            raise ValueError(f"move_temperature는 0 이상이어야 합니다: {self.move_temperature}")
        if not (0.0 <= self.dirichlet_epsilon <= 1.0):
            raise ValueError(f"dirichlet_epsilon은 [0.0, 1.0] 범위여야 합니다: {self.dirichlet_epsilon}")
        if self.dirichlet_alpha <= 0.0:
            raise ValueError(f"dirichlet_alpha는 0보다 커야 합니다: {self.dirichlet_alpha}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ZeroMCTSConfig":
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - valid_fields
        if unknown:
            raise ValueError(f"알 수 없는 Zero MCTS 설정 키가 포함되어 있습니다: {sorted(unknown)}")
        parsed: dict[str, Any] = {}
        for k, v in data.items():
            if k in _PATH_FIELDS and v is not None:
                parsed[k] = Path(v)
            else:
                parsed[k] = v
        return cls(**parsed)

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_ZERO_MCTS_CONFIG_PATH) -> "ZeroMCTSConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"YAML 설정은 매핑(dict) 형식이어야 합니다: {path}")
        return cls.from_dict(raw)
