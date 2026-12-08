"""AlphaGo Zero 전용 15x15 렌주 상태 인코더 및 8방향 Dihedral(D4) 대칭 증강 유틸리티.

지원 모드:
    - compact (기본, 4채널 + 선택적 금수 1채널):
        * 0: 현재 차례 플레이어의 돌
        * 1: 상대 플레이어의 돌
        * 2: 직전 착수 위치 one-hot
        * 3: 현재 차례가 흑인지 여부 (흑=1, 백=0)
        * (선택) 마지막 채널: 현재 보드에서 흑의 금수 위치 (include_forbidden=True, 흑/백 차례 모두)
    - board_history (AlphaGo Zero 논문 원형, 2*T + 1 채널 + 선택적 금수 1채널):
        * 2*t     : t수 전 보드에서 현재 차례 플레이어의 돌 (t = 0 .. T-1)
        * 2*t + 1 : t수 전 보드에서 상대 플레이어의 돌
        * 2*T     : 현재 차례가 흑인지 여부 (흑=1, 백=0)
        * (선택) 마지막 채널: 현재 보드에서 흑의 금수 위치 (흑/백 차례 모두)
"""

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from src.common.symmetry import apply_dihedral_policy, apply_dihedral_state
from src.env.renju import BLACK, BOARD_SIZE, EMPTY, NUM_CELLS, RenjuEnv

HistoryMode = Literal["compact", "board_history"]


def black_forbidden_mask(board: np.ndarray) -> np.ndarray:
    """현재 보드에서 흑이 착수할 수 없는 빈칸(3-3, 4-4, 장목) `bool[225]`를 반환합니다.

    차례와 무관하게 계산합니다. 백 차례에도 흑의 금수 위치는 백이 흑을 금수로 몰아
    이기는 수를 판단하는 데 필요한 규칙 정보입니다.
    """
    env = RenjuEnv.__new__(RenjuEnv)
    env.board = np.ascontiguousarray(board)
    env.current_player = BLACK
    env.move_history = []
    env.done = False
    env.winner = EMPTY
    return (board.reshape(-1) == EMPTY) & ~env.get_legal_mask()


class ZeroStateEncoder:
    """AlphaGo Zero용 15x15 렌주 보드 상태 인코더."""

    def __init__(
        self,
        history_mode: HistoryMode = "compact",
        history_steps: int = 8,
        include_forbidden: bool = False,
    ) -> None:
        if history_mode not in ("compact", "board_history"):
            raise ValueError(f"지원하지 않는 history_mode입니다: {history_mode!r}")
        if history_steps < 1:
            raise ValueError(f"history_steps는 1 이상이어야 합니다: {history_steps}")
        self.history_mode: HistoryMode = history_mode
        self.history_steps: int = int(history_steps)
        self.include_forbidden: bool = bool(include_forbidden)

    @property
    def num_channels(self) -> int:
        if self.history_mode == "compact":
            base = 4
        else:
            base = 2 * self.history_steps + 1
        return base + int(self.include_forbidden)

    @property
    def config(self) -> dict[str, Any]:
        return {
            "history_mode": self.history_mode,
            "history_steps": self.history_steps,
            "include_forbidden": self.include_forbidden,
        }

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "ZeroStateEncoder":
        cfg = cfg or {}
        return cls(
            history_mode=cfg.get("history_mode", "compact"),
            history_steps=int(cfg.get("history_steps", 8)),
            include_forbidden=bool(cfg.get("include_forbidden", False)),
        )

    def encode_state(
        self,
        board: np.ndarray,
        current_player: int,
        move_history: Sequence[int] | np.ndarray = (),
        forbidden_mask: np.ndarray | None = None,
        *,
        dtype: np.dtype | type = np.float32,
    ) -> np.ndarray:
        """보드 상태를 `[C, 15, 15]` 배열로 인코딩합니다."""
        planes = np.zeros((self.num_channels, BOARD_SIZE, BOARD_SIZE), dtype=dtype)

        if self.history_mode == "compact":
            planes[0] = board == current_player
            planes[1] = board == -current_player
            if len(move_history) > 0:
                last_action = int(move_history[-1])
                r, c = divmod(last_action, BOARD_SIZE)
                planes[2, r, c] = 1
            if current_player == BLACK:
                planes[3] = 1
        else:
            # 렌주에서는 돌이 따이지 않으므로 최근 착수를 역순으로 지워 과거 보드를 정확히 복원
            hist_board = board.copy()
            hist_len = len(move_history)
            for t in range(self.history_steps):
                planes[2 * t] = hist_board == current_player
                planes[2 * t + 1] = hist_board == -current_player
                if t + 1 <= hist_len:
                    act = int(move_history[hist_len - 1 - t])
                    r, c = divmod(act, BOARD_SIZE)
                    hist_board[r, c] = EMPTY
            if current_player == BLACK:
                planes[2 * self.history_steps] = 1

        if self.include_forbidden:
            if forbidden_mask is None:
                forbidden_mask = black_forbidden_mask(board)
            planes[-1] = forbidden_mask.reshape(BOARD_SIZE, BOARD_SIZE)

        return planes

    def encode_env(
        self,
        env: RenjuEnv,
        *,
        dtype: np.dtype | type = np.float32,
        legal_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """`RenjuEnv`의 현재 상태를 `[C, 15, 15]` 텐서로 인코딩합니다."""
        forbidden_mask = None
        if self.include_forbidden:
            if env.done:
                forbidden_mask = np.zeros(NUM_CELLS, dtype=np.bool_)
            elif env.current_player == BLACK and legal_mask is not None:
                # 흑 차례에는 이미 계산된 합법수 마스크를 재사용
                forbidden_mask = (env.board.reshape(-1) == EMPTY) & ~legal_mask
            else:
                forbidden_mask = black_forbidden_mask(env.board)
        return self.encode_state(
            env.board,
            env.current_player,
            env.move_history,
            forbidden_mask,
            dtype=dtype,
        )

    def encode_env_uint8(
        self,
        env: RenjuEnv,
        *,
        legal_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """ReplayBuffer 저장용 경량 `uint8[C, 15, 15]` 표현을 반환합니다."""
        return self.encode_env(env, dtype=np.uint8, legal_mask=legal_mask)


def augment_batch(
    states: np.ndarray,
    policies: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """미니배치 `(states[B, C, 15, 15], policies[B, 225])`의 각 샘플에 독립적인 랜덤 D4 대칭을 적용합니다."""
    batch_size = states.shape[0]
    sym_ids = rng.integers(0, 8, size=batch_size)
    aug_states = np.empty_like(states)
    aug_policies = np.empty_like(policies)
    for i in range(batch_size):
        sid = int(sym_ids[i])
        aug_states[i] = apply_dihedral_state(states[i], sid)
        aug_policies[i] = apply_dihedral_policy(policies[i], sid)
    return aug_states, aug_policies
