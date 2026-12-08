"""AlphaGo / AlphaGo Zero 등 모든 AI 엔진이 공유하는 탐색 결과 및 플레이어 인터페이스."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from src.env.renju import RenjuEnv


@dataclass
class SearchResult:
    """한 수에 대한 MCTS 탐색 결과 및 진단 통계."""

    action: int
    visit_distribution: np.ndarray
    q_value: float
    win_rate: float
    simulations: int
    elapsed_sec: float
    top_moves: list[dict[str, float | int]]


@runtime_checkable
class BasePlayer(Protocol):
    """CLI 및 웹 대국에서 사용하는 공통 AI 플레이어 인터페이스."""

    name: str

    def reset(self) -> None: ...

    def notify_move(self, action: int) -> None: ...

    def select_move(self, env: RenjuEnv) -> int | SearchResult: ...


@runtime_checkable
class SearchPlayer(Protocol):
    """시뮬레이션 예산 또는 시간 제한을 지정할 수 있는 MCTS 플레이어 인터페이스."""

    name: str

    def reset(self) -> None: ...

    def notify_move(self, action: int) -> None: ...

    def select_move(
        self,
        env: RenjuEnv,
        *,
        num_simulations: int | None = None,
        time_limit: float | None = None,
    ) -> SearchResult: ...
