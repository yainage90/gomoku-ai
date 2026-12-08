"""AlphaGo 1 MCTS 탐색 트리 노드 구현.

각 노드는 하나의 보드 상태 `s`를 나타내며, 225개 행동에 대한 엣지 통계:
    - P(s, a): 사전 확률 (SL/RL Policy Network)
    - N(s, a): 방문 횟수
    - W(s, a): 누적 가치 합 (현재 노드 `to_play` 시점 기준)
    - Q(s, a) = W(s, a) / N(s, a) (미방문 시 0.0)
를 벡터화된 NumPy 배열로 저장하여 PUCT 선택을 고속으로 수행합니다.
"""

import math

import numpy as np

from src.env.renju import NUM_CELLS


class MCTSNode:
    """AlphaGo 1 PUCT 기반 MCTS 트리 노드."""

    __slots__ = (
        "to_play",
        "is_expanded",
        "total_visits",
        "legal_actions",
        "priors",
        "visit_counts",
        "value_sums",
        "children",
    )

    def __init__(self, to_play: int) -> None:
        self.to_play: int = to_play
        self.is_expanded: bool = False
        self.total_visits: int = 0

        # 확장 시점에 합법수 기준으로 초기화됨
        self.legal_actions: np.ndarray = np.empty(0, dtype=np.int32)
        self.priors: np.ndarray = np.empty(0, dtype=np.float32)
        self.visit_counts: np.ndarray = np.empty(0, dtype=np.int32)
        self.value_sums: np.ndarray = np.empty(0, dtype=np.float64)
        self.children: dict[int, MCTSNode] = {}

    def expand(self, legal_mask: np.ndarray, priors_full: np.ndarray) -> None:
        """노드를 확장하고 합법수에 대한 사전 확률 `P(s, a)`를 저장합니다.

        Args:
            legal_mask: 길이 225 boolean 배열.
            priors_full: 길이 225 float 배열 (합법수 위 확률 분포).
        """
        legal_actions = np.flatnonzero(legal_mask).astype(np.int32, copy=False)
        priors = np.asarray(priors_full[legal_actions], dtype=np.float32)
        prior_sum = float(priors.sum())
        if prior_sum > 0.0 and np.isfinite(prior_sum):
            priors = priors / prior_sum
        elif len(legal_actions) > 0:
            priors = np.full(len(legal_actions), 1.0 / len(legal_actions), dtype=np.float32)

        self.legal_actions = legal_actions
        self.priors = priors
        self.visit_counts = np.zeros(len(legal_actions), dtype=np.int32)
        self.value_sums = np.zeros(len(legal_actions), dtype=np.float64)
        self.is_expanded = True

    def add_dirichlet_noise(
        self,
        alpha: float,
        epsilon: float,
        rng: np.random.Generator,
    ) -> None:
        """루트 노드의 사전 확률에 Dirichlet 탐색 노이즈를 혼합합니다."""
        if not self.is_expanded or len(self.legal_actions) == 0 or epsilon <= 0.0:
            return
        noise = rng.dirichlet(np.full(len(self.legal_actions), alpha, dtype=np.float64))
        self.priors = ((1.0 - epsilon) * self.priors + epsilon * noise).astype(np.float32)

    def select_action_idx(self, c_puct: float) -> tuple[int, int]:
        """PUCT 공식을 최대화하는 `(local_idx, action)`을 반환합니다.

        PUCT(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(max(1, sum_b N(s, b))) / (1 + N(s, a))
        """
        visits = self.visit_counts
        q_values = np.divide(
            self.value_sums,
            visits,
            out=np.zeros_like(self.value_sums, dtype=np.float64),
            where=visits > 0,
        )
        sqrt_total = math.sqrt(max(1, self.total_visits))
        u_values = c_puct * self.priors * (sqrt_total / (1.0 + visits))
        scores = q_values + u_values
        best_idx = int(np.argmax(scores))
        return best_idx, int(self.legal_actions[best_idx])

    def update_edge(self, local_idx: int, value: float) -> None:
        """선택된 엣지(`local_idx`)의 방문 횟수와 누적 가치를 갱신합니다."""
        self.visit_counts[local_idx] += 1
        self.value_sums[local_idx] += value
        self.total_visits += 1

    def get_visit_distribution(self) -> np.ndarray:
        """전체 225칸 기준 방문 횟수 분포(합=1)를 반환합니다."""
        dist = np.zeros(NUM_CELLS, dtype=np.float32)
        if not self.is_expanded or self.total_visits == 0:
            return dist
        dist[self.legal_actions] = self.visit_counts / float(self.total_visits)
        return dist

    def top_moves(self, k: int = 5) -> list[dict[str, float | int]]:
        """방문 횟수(동률 시 Q값, 사전확률 순) 기준 상위 `k`개 후보수 통계를 반환합니다."""
        if not self.is_expanded or len(self.legal_actions) == 0:
            return []
        visits = self.visit_counts
        q_values = np.divide(
            self.value_sums,
            visits,
            out=np.zeros_like(self.value_sums, dtype=np.float64),
            where=visits > 0,
        )
        order = np.lexsort((-self.priors, -q_values, -visits))
        result: list[dict[str, float | int]] = []
        for idx in order[:k]:
            i = int(idx)
            result.append(
                {
                    "action": int(self.legal_actions[i]),
                    "visits": int(visits[i]),
                    "q_value": float(q_values[i]),
                    "prior": float(self.priors[i]),
                }
            )
        return result
