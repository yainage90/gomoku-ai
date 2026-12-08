"""SL, RL, Value 네트워크 및 MCTS가 공통으로 사용하는 15x15 렌주 상태 인코더.

출력 텐서: float32[C, 15, 15] (현재 차례 플레이어 시점)
    - 0: 현재 차례 플레이어의 돌
    - 1: 상대 플레이어의 돌
    - 2: 빈 칸
    - 3: 현재 차례가 흑인지 여부 (흑=1.0, 백=0.0)
    - 4: 상수 1.0 평면 (CNN 보드 경계 인식용)
    - 5 .. 5+H-1: 최근 H수 착수 위치 one-hot (기본 H=4)
    - (선택) 마지막 채널: 흑 금수 위치 (include_forbidden=True일 때, 백 차례는 0.0)
"""

from collections.abc import Sequence
import numpy as np
from src.env.renju import BLACK, BOARD_SIZE, EMPTY, WHITE, RenjuEnv

BASE_CHANNELS = 5


class StateEncoder:
    """15x15 렌주 보드 상태를 `float32[C, 15, 15]` 텐서로 변환합니다."""

    def __init__(self, history_len: int = 4, include_forbidden: bool = False) -> None:
        self.history_len = history_len
        self.include_forbidden = include_forbidden

    @property
    def num_channels(self) -> int:
        return BASE_CHANNELS + self.history_len + int(self.include_forbidden)

    def encode_state(
        self,
        board: np.ndarray,
        current_player: int,
        move_history: Sequence[int] | np.ndarray = (),
        forbidden_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        planes = np.zeros((self.num_channels, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

        planes[0] = board == current_player
        planes[1] = board == -current_player
        planes[2] = board == EMPTY
        if current_player == BLACK:
            planes[3] = 1.0
        planes[4] = 1.0

        # 최근 history_len수 착수 위치
        if self.history_len > 0:
            for i, action in enumerate(reversed(move_history[-self.history_len :])):
                r, c = divmod(int(action), BOARD_SIZE)
                planes[BASE_CHANNELS + i, r, c] = 1.0

        # 선택: 흑 금수 채널
        if self.include_forbidden and current_player == BLACK:
            if forbidden_mask is None:
                env = RenjuEnv.__new__(RenjuEnv)
                env.board = board.copy()
                env.current_player = BLACK
                env.move_history = []
                env.done = False
                env.winner = EMPTY
                forbidden_mask = (board.reshape(-1) == EMPTY) & ~env.get_legal_mask()
            planes[-1] = forbidden_mask.reshape(BOARD_SIZE, BOARD_SIZE)

        return planes

    def encode_env(self, env: RenjuEnv) -> np.ndarray:
        """`RenjuEnv`의 현재 상태를 인코딩합니다."""
        forbidden_mask = None
        if self.include_forbidden and env.current_player == BLACK and not env.done:
            forbidden_mask = (env.board.reshape(-1) == EMPTY) & ~env.get_legal_mask()
        return self.encode_state(env.board, env.current_player, env.move_history, forbidden_mask)

    def encode_from_moves(self, moves: Sequence[int] | np.ndarray, move_idx: int) -> np.ndarray:
        """기보 배열 `moves`에서 `move_idx`번째 착수 직전 상태를 인코딩합니다."""
        board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        prefix = moves[:move_idx]
        if move_idx > 0:
            arr = np.asarray(prefix, dtype=np.int32)
            rows, cols = arr // BOARD_SIZE, arr % BOARD_SIZE
            board[rows[0::2], cols[0::2]] = BLACK
            board[rows[1::2], cols[1::2]] = WHITE

        current_player = BLACK if (move_idx % 2 == 0) else WHITE
        return self.encode_state(board, current_player, prefix)
