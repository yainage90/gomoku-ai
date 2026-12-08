"""AlphaGo Zero MCTS 탐색 트리 노드 구현.

특징:
    - 벡터화 NumPy 배열로 PUCT 선택 고속화
    - `raw_priors`를 별도 보관해 서브트리 재사용 시 Dirichlet 노이즈가 중복 누적되지 않음
    - 학습 타깃용 정규화 방문 분포 `pi(a) = N(s, a) / sum_b N(s, b)` 제공
"""

import ctypes
import math
from pathlib import Path
import subprocess

import numpy as np

from src.env.renju import NUM_CELLS


def _load_fast_puct() -> ctypes.CDLL | None:
    """PUCT 선택 C 공유 라이브러리(`_puct_fast.so`)를 로드(필요 시 자동 컴파일)합니다."""
    mcts_dir = Path(__file__).resolve().parent
    c_path = mcts_dir / "_puct_fast.c"
    so_path = mcts_dir / "_puct_fast.so"
    if not c_path.exists():
        return None
    if not so_path.exists() or so_path.stat().st_mtime < c_path.stat().st_mtime:
        tmp_path = so_path.with_suffix(f".so.tmp{id(c_path)}")
        try:
            subprocess.run(
                [
                    "gcc", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                    str(c_path), "-o", str(tmp_path), "-lm",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            tmp_path.replace(so_path)  # 원자적 교체 (실행 중 프로세스가 매핑한 .so 보호)
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.puct_select
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ]
        fn.restype = ctypes.c_int
        return fn
    except (OSError, AttributeError):
        return None


_PUCT_SELECT = _load_fast_puct()


class ZeroMCTSNode:
    """AlphaGo Zero PUCT 기반 MCTS 트리 노드."""

    __slots__ = (
        "to_play",
        "is_expanded",
        "total_visits",
        "legal_actions",
        "raw_priors",
        "priors",
        "visit_counts",
        "value_sums",
        "children",
        "_ptrs",
    )

    def __init__(self, to_play: int) -> None:
        self.to_play: int = to_play
        self.is_expanded: bool = False
        self.total_visits: int = 0

        self.legal_actions: np.ndarray = np.empty(0, dtype=np.int32)
        self.raw_priors: np.ndarray = np.empty(0, dtype=np.float32)
        self.priors: np.ndarray = np.empty(0, dtype=np.float32)
        self.visit_counts: np.ndarray = np.empty(0, dtype=np.int32)
        self.value_sums: np.ndarray = np.empty(0, dtype=np.float64)
        self.children: dict[int, ZeroMCTSNode] = {}
        # C PUCT 선택용 (priors, visit_counts, value_sums) 데이터 주소 캐시
        self._ptrs: tuple[int, int, int] | None = None

    def _refresh_ptrs(self) -> None:
        """배열 교체(확장/노이즈) 후 C 선택기에 넘길 데이터 주소를 갱신합니다."""
        self._ptrs = (
            self.priors.ctypes.data,
            self.visit_counts.ctypes.data,
            self.value_sums.ctypes.data,
        )

    def expand(self, legal_mask: np.ndarray, priors_full: np.ndarray) -> None:
        """노드를 확장하고 합법수에 대한 사전 확률 `P(s, a)`를 저장합니다."""
        legal_actions = np.flatnonzero(legal_mask).astype(np.int32, copy=False)
        priors = np.asarray(priors_full[legal_actions], dtype=np.float32)
        prior_sum = float(priors.sum())
        if prior_sum > 0.0 and np.isfinite(prior_sum):
            priors = priors / prior_sum
        elif len(legal_actions) > 0:
            priors = np.full(len(legal_actions), 1.0 / len(legal_actions), dtype=np.float32)

        self.legal_actions = legal_actions
        self.raw_priors = priors
        self.priors = priors
        self.visit_counts = np.zeros(len(legal_actions), dtype=np.int32)
        self.value_sums = np.zeros(len(legal_actions), dtype=np.float64)
        self.is_expanded = True
        self._refresh_ptrs()

    def apply_dirichlet_noise(
        self,
        alpha: float,
        epsilon: float,
        rng: np.random.Generator,
    ) -> None:
        """`raw_priors`를 기준으로 Dirichlet 노이즈를 비파괴 혼합합니다."""
        if not self.is_expanded or len(self.legal_actions) == 0 or epsilon <= 0.0:
            return
        noise = rng.dirichlet(np.full(len(self.legal_actions), alpha, dtype=np.float64))
        self.priors = np.ascontiguousarray(
            ((1.0 - epsilon) * self.raw_priors + epsilon * noise).astype(np.float32)
        )
        self._refresh_ptrs()

    def clear_dirichlet_noise(self) -> None:
        """노이즈가 적용된 `priors`를 원래 신경망 사전 확률(`raw_priors`)로 복원합니다."""
        if self.is_expanded and self.priors is not self.raw_priors:
            self.priors = self.raw_priors
            self._refresh_ptrs()

    def select_action_idx(self, c_puct: float) -> tuple[int, int]:
        """PUCT 공식을 최대화하는 `(local_idx, action)`을 반환합니다.

        PUCT(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(max(1, sum_b N(s, b))) / (1 + N(s, a))
        """
        ptrs = self._ptrs
        if _PUCT_SELECT is not None and ptrs is not None:
            best_idx = _PUCT_SELECT(
                ptrs[0], ptrs[1], ptrs[2],
                len(self.legal_actions), self.total_visits, c_puct,
            )
            return best_idx, int(self.legal_actions[best_idx])
        return self._select_action_idx_numpy(c_puct)

    def _select_action_idx_numpy(self, c_puct: float) -> tuple[int, int]:
        """`select_action_idx`의 NumPy 참조 구현 (C 라이브러리 미사용 시 폴백, 검증용)."""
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

    def root_value(self) -> float:
        """현재 노드에서 탐색된 평균 가치 `[-1, 1]`를 반환합니다."""
        if self.total_visits == 0:
            return 0.0
        return float(self.value_sums.sum() / float(self.total_visits))

    def get_policy_target(self) -> np.ndarray:
        """학습 타깃용 225칸 정규화 방문 분포 `pi(a) = N(s, a) / sum N`을 반환합니다."""
        dist = np.zeros(NUM_CELLS, dtype=np.float32)
        if not self.is_expanded or len(self.legal_actions) == 0:
            return dist
        if self.total_visits > 0:
            dist[self.legal_actions] = self.visit_counts / float(self.total_visits)
        else:
            dist[self.legal_actions] = self.raw_priors
        return dist

    def sample_action(
        self,
        temperature: float,
        rng: np.random.Generator,
    ) -> tuple[int, float]:
        """온도 `temperature`에 따라 착수 `(action, q_value)`를 선택합니다."""
        visits = self.visit_counts
        q_values = np.divide(
            self.value_sums,
            visits,
            out=np.zeros_like(self.value_sums, dtype=np.float64),
            where=visits > 0,
        )

        if temperature <= 1e-6 or self.total_visits == 0:
            order = np.lexsort((-self.raw_priors, -q_values, -visits))
            best_idx = int(order[0])
        else:
            counts = visits.astype(np.float64)
            if counts.sum() <= 0.0:
                probs = self.raw_priors.astype(np.float64)
                probs = probs / probs.sum()
            elif abs(temperature - 1.0) <= 1e-6:
                probs = counts / counts.sum()
            else:
                scaled = np.power(counts, 1.0 / temperature)
                probs = scaled / scaled.sum()
            best_idx = int(rng.choice(len(self.legal_actions), p=probs))

        return int(self.legal_actions[best_idx]), float(q_values[best_idx])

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
        order = np.lexsort((-self.raw_priors, -q_values, -visits))
        result: list[dict[str, float | int]] = []
        for idx in order[:k]:
            i = int(idx)
            result.append(
                {
                    "action": int(self.legal_actions[i]),
                    "visits": int(visits[i]),
                    "q_value": float(q_values[i]),
                    "prior": float(self.raw_priors[i]),
                }
            )
        return result
