"""흑 금수 규칙(3-3, 4-4, 장목)을 포함한 15x15 렌주 게임 환경입니다.

적용 규칙 (오프닝 제한 없는 일반 온라인 15x15 렌주):
    - 보드 크기: 15x15 (행동 인덱스 0..224, action = row * 15 + col)
    - 흑(1) 선공, 백(-1) 후공
    - 백은 5목 이상(6목 포함)이면 승리 (금수 없음)
    - 흑은 정확히 5목이면 승리 (5목 승리는 모든 금수보다 우선)
    - 흑 금수 조건 (정확히 5목이 아닐 때):
        1. 장목 (6목 이상 연속)
        2. 4-4 (한 직선 위에서 4가 2개 생기는 경우 포함)
        3. 3-3 (재귀적 금수 검증을 포함한 활삼 2개 이상)
"""

import ctypes
from pathlib import Path
import subprocess

import numpy as np

BOARD_SIZE = 15
NUM_CELLS = BOARD_SIZE * BOARD_SIZE

EMPTY = 0
BLACK = 1
WHITE = -1

# 4개 탐색 축: 가로, 세로, 주대각선(↘), 역대각선(↙)
DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 0),
    (1, 1),
    (1, -1),
)

_REASON_CODES: tuple[str | None, ...] = (None, "overline", "double_four", "double_three")


def _load_fast_renju() -> ctypes.CDLL | None:
    """렌주 규칙 C 공유 라이브러리(`_renju_fast.so`)를 로드(필요 시 자동 컴파일)합니다."""
    env_dir = Path(__file__).resolve().parent
    c_path = env_dir / "_renju_fast.c"
    so_path = env_dir / "_renju_fast.so"
    if not c_path.exists():
        return None
    if not so_path.exists() or so_path.stat().st_mtime < c_path.stat().st_mtime:
        try:
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        i8_ptr = ctypes.POINTER(ctypes.c_int8)
        u8_ptr = ctypes.POINTER(ctypes.c_uint8)
        i32_ptr = ctypes.POINTER(ctypes.c_int32)

        lib.renju_get_forbidden_reason.argtypes = [i8_ptr, ctypes.c_int, ctypes.c_int]
        lib.renju_get_forbidden_reason.restype = ctypes.c_int

        lib.renju_get_legal_mask.argtypes = [i8_ptr, ctypes.c_int, u8_ptr]
        lib.renju_get_legal_mask.restype = None

        lib.renju_find_winning_moves.argtypes = [i8_ptr, ctypes.c_int, i32_ptr]
        lib.renju_find_winning_moves.restype = ctypes.c_int

        lib.renju_tactics.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.renju_tactics.restype = ctypes.c_int
        return lib
    except OSError:
        return None


_FAST_RENJU = _load_fast_renju()

# RenjuEnv.tactics() 반환 코드
TAC_NONE = 0
TAC_WIN_NOW = 1
TAC_FORCED = 2
TAC_LOSE = 3
TAC_VCF_WIN = 4
TAC_VCT_WIN = 5

# tactics() 출력 버퍼 (프로세스 단일 스레드 사용 전제, 호출마다 즉시 복사해 반환)
_TAC_OUT = np.empty(NUM_CELLS, dtype=np.int32)
_TAC_N = np.zeros(1, dtype=np.int32)
_TAC_OUT_PTR = _TAC_OUT.ctypes.data
_TAC_N_PTR = _TAC_N.ctypes.data


class RenjuEnv:
    """SL, RL 자가 대국, Value 학습, MCTS에서 공통으로 사용하는 15x15 렌주 환경."""

    __slots__ = ("board", "current_player", "move_history", "done", "winner")

    def __init__(self) -> None:
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.current_player = BLACK
        self.move_history: list[int] = []
        self.done = False
        self.winner = EMPTY

    def reset(self) -> np.ndarray:
        """보드를 초기 빈 상태로 되돌리고 복사본을 반환합니다."""
        self.board.fill(EMPTY)
        self.current_player = BLACK
        self.move_history.clear()
        self.done = False
        self.winner = EMPTY
        return self.board.copy()

    def clone(self) -> RenjuEnv:
        """현재 환경 상태를 빠르게 깊은 복사합니다 (MCTS 트리 탐색용)."""
        env = RenjuEnv.__new__(RenjuEnv)
        env.board = self.board.copy()
        env.current_player = self.current_player
        env.move_history = self.move_history.copy()
        env.done = self.done
        env.winner = self.winner
        return env

    # ------------------------------------------------------------------
    # 내부 직선 탐색 헬퍼 메서드
    # ------------------------------------------------------------------

    def _count_consecutive(self, r: int, c: int, dr: int, dc: int, color: int) -> int:
        """(r, c)를 지나며 (dr, dc) 방향으로 연속된 `color` 돌의 개수를 셉니다."""
        board = self.board
        count = 1

        nr, nc = r + dr, c + dc
        while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and board[nr, nc] == color:
            count += 1
            nr += dr
            nc += dc

        nr, nc = r - dr, c - dc
        while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and board[nr, nc] == color:
            count += 1
            nr -= dr
            nc -= dc

        return count

    def _is_exact_five(self, r: int, c: int, color: int) -> bool:
        """(r, c)에 놓인 돌이 어느 한 방향에서라도 정확히 5목을 이루는지 확인합니다."""
        for dr, dc in DIRECTIONS:
            if self._count_consecutive(r, c, dr, dc, color) == 5:
                return True
        return False

    def _is_five_or_more(self, r: int, c: int, color: int) -> bool:
        """(r, c)에 놓인 돌이 어느 한 방향에서라도 5목 이상을 이루는지 확인합니다."""
        for dr, dc in DIRECTIONS:
            if self._count_consecutive(r, c, dr, dc, color) >= 5:
                return True
        return False

    def _has_overline(self, r: int, c: int, color: int) -> bool:
        """(r, c)에 놓인 돌이 어느 한 방향에서라도 6목 이상(장목)을 이루는지 확인합니다."""
        for dr, dc in DIRECTIONS:
            if self._count_consecutive(r, c, dr, dc, color) >= 6:
                return True
        return False

    def _find_five_makers(self, r: int, c: int, dr: int, dc: int) -> list[int]:
        """(dr, dc) 직선 위 거리 4 이내의 빈 칸 중, 흑을 놓았을 때 정확히 5목이 되는 오프셋 `k` 목록을 반환합니다.

        호출 시점에 board[r, c] == BLACK이라고 가정합니다.
        백돌이나 보드 경계를 만나면 해당 방향 탐색을 중단합니다.
        """
        board = self.board
        makers: list[int] = []

        for sign in (1, -1):
            for step in range(1, 5):
                k = sign * step
                nr, nc = r + k * dr, c + k * dc
                if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                    break
                cell = board[nr, nc]
                if cell == WHITE:
                    break
                if cell == EMPTY:
                    board[nr, nc] = BLACK
                    is_five = self._count_consecutive(r, c, dr, dc, BLACK) == 5
                    board[nr, nc] = EMPTY
                    if is_five:
                        makers.append(k)

        return makers

    def _count_fours_in_direction(self, r: int, c: int, dr: int, dc: int) -> int:
        """(r, c)에 흑돌을 놓아 (dr, dc) 방향에 생성된 서로 다른 '4'의 개수를 반환합니다.

        호출 시점에 board[r, c] == BLACK이며 5목 이상이 아님을 가정합니다.
        - five-maker 0개 -> 4 없음 (0)
        - five-maker 1개 -> 막힌 4 또는 띄어진 4 1개 (1)
        - five-maker 2개 ->
            두 지점 간 거리가 5이고 사이 4칸이 모두 흑돌이면 열린 4 1개 (1)
            그 외(예: X _ X [X] X _ X)는 한 직선 위 4-4 (2)
        """
        makers = self._find_five_makers(r, c, dr, dc)
        n = len(makers)
        if n <= 1:
            return n
        if n == 2:
            k1, k2 = (makers[0], makers[1]) if makers[0] < makers[1] else (makers[1], makers[0])
            if k2 - k1 == 5:
                # k1과 k2 사이 4칸이 모두 흑돌인 연속 열린 4인지 확인
                board = self.board
                if all(board[r + k * dr, c + k * dc] == BLACK for k in range(k1 + 1, k2)):
                    return 1
            return 2
        return 2

    def _is_open_four_in_direction(self, r: int, c: int, dr: int, dc: int) -> bool:
        """(r, c)의 흑돌이 (dr, dc) 방향에서 양쪽 모두 정확히 5목이 되는 열린 4(`_ X X X X _`)인지 확인합니다."""
        makers = self._find_five_makers(r, c, dr, dc)
        if len(makers) != 2:
            return False
        k1, k2 = (makers[0], makers[1]) if makers[0] < makers[1] else (makers[1], makers[0])
        if k2 - k1 != 5:
            return False
        board = self.board
        return all(board[r + k * dr, c + k * dc] == BLACK for k in range(k1 + 1, k2))

    def _is_open_three_in_direction(self, r: int, c: int, dr: int, dc: int) -> bool:
        """(r, c)의 흑돌이 (dr, dc) 방향에서 유효한 열린 3(활삼)을 이루는지 확인합니다.

        공식 렌주 규칙에 따라, 거리 3 이내의 빈 칸 `p`에 흑을 한 수 더 두었을 때:
            1. (r, c)를 포함하는 연속 열린 4가 만들어지고,
            2. `p` 자체가 흑의 금수 자리가 아니어야 (재귀 판정)
        유효한 열린 3으로 인정합니다.
        """
        board = self.board
        for sign in (1, -1):
            for step in range(1, 4):
                nr, nc = r + sign * step * dr, c + sign * step * dc
                if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                    break
                cell = board[nr, nc]
                if cell == WHITE:
                    break
                if cell == EMPTY:
                    board[nr, nc] = BLACK
                    makes_five = self._is_exact_five(nr, nc, BLACK)
                    makes_open_four = (
                        not makes_five
                        and self._count_consecutive(r, c, dr, dc, BLACK) == 4
                        and self._is_open_four_in_direction(r, c, dr, dc)
                    )
                    board[nr, nc] = EMPTY
                    if makes_open_four and not self.is_forbidden(nr, nc):
                        return True
        return False

    # ------------------------------------------------------------------
    # 공개 규칙 및 착수 인터페이스
    # ------------------------------------------------------------------

    def get_forbidden_reason(self, row: int, col: int) -> str | None:
        """빈 칸 (row, col)에 흑돌을 두는 것이 금수라면 사유를 반환합니다.

        Returns:
            "overline" (장목), "double_four" (4-4), "double_three" (3-3) 중 하나.
            금수가 아니면 None.
        """
        if _FAST_RENJU is not None and self.board.flags.c_contiguous:
            code = _FAST_RENJU.renju_get_forbidden_reason(
                self.board.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(row),
                int(col),
            )
            return _REASON_CODES[code]
        return self._get_forbidden_reason_py(row, col)

    def _get_forbidden_reason_py(self, row: int, col: int) -> str | None:
        """순수 파이썬 기반 금수 사유 판정(C 확장 미사용 환경용 폴백)."""
        if self.board[row, col] != EMPTY:
            return None

        self.board[row, col] = BLACK
        try:
            # 1. 정확히 5목 승리는 모든 금수 규칙보다 우선함
            if self._is_exact_five(row, col, BLACK):
                return None

            # 2. 장목 (6목 이상)
            if self._has_overline(row, col, BLACK):
                return "overline"

            # 3. 4-4 (Double-Four)
            four_count = 0
            dir_has_four = [False, False, False, False]
            for i, (dr, dc) in enumerate(DIRECTIONS):
                fours = self._count_fours_in_direction(row, col, dr, dc)
                if fours > 0:
                    dir_has_four[i] = True
                    four_count += fours
                    if four_count >= 2:
                        return "double_four"

            # 4. 3-3 (Double-Three) — 이미 4가 만들어진 방향은 제외하고 검사
            three_count = 0
            for i, (dr, dc) in enumerate(DIRECTIONS):
                if dir_has_four[i]:
                    continue
                if self._is_open_three_in_direction(row, col, dr, dc):
                    three_count += 1
                    if three_count >= 2:
                        return "double_three"

            return None
        finally:
            self.board[row, col] = EMPTY

    def is_forbidden(self, row: int, col: int) -> bool:
        """빈 칸 (row, col)에 흑돌을 두는 것이 금수인지 판정합니다."""
        return self.get_forbidden_reason(row, col) is not None

    def is_legal(self, action: int) -> bool:
        """현재 차례 플레이어에게 `action`(0..224)이 합법수인지 반환합니다."""
        if self.done or not (0 <= action < NUM_CELLS):
            return False
        r, c = divmod(action, BOARD_SIZE)
        if self.board[r, c] != EMPTY:
            return False
        if self.current_player == BLACK and self.is_forbidden(r, c):
            return False
        return True

    def _count_axis_stones(self, color_2d: np.ndarray) -> np.ndarray:
        """각 칸 기준 4개 축 각각에서 직선 거리 1..4 이내에 놓인 돌 개수 `[4, 15, 15]`를 반환합니다."""
        axis_counts = np.zeros((4, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        stones_u8 = color_2d.astype(np.uint8)
        for d, (dr, dc) in enumerate(DIRECTIONS):
            acc = axis_counts[d]
            for step in range(1, 5):
                for sign in (1, -1):
                    sr = sign * step * dr
                    sc = sign * step * dc
                    r_src = slice(max(0, -sr), min(BOARD_SIZE, BOARD_SIZE - sr))
                    r_dst = slice(max(0, sr), min(BOARD_SIZE, BOARD_SIZE + sr))
                    c_src = slice(max(0, -sc), min(BOARD_SIZE, BOARD_SIZE - sc))
                    c_dst = slice(max(0, sc), min(BOARD_SIZE, BOARD_SIZE + sc))
                    acc[r_dst, c_dst] += stones_u8[r_src, c_src]
        return axis_counts

    def find_winning_moves(self, color: int | None = None) -> list[int]:
        """`color`(기본값 `current_player`)가 한 수로 즉시 승리하는 착수 목록을 반환합니다."""
        if self.done:
            return []
        target_color = self.current_player if color is None else int(color)
        if _FAST_RENJU is not None and self.board.flags.c_contiguous:
            out = np.empty(NUM_CELLS, dtype=np.int32)
            n = _FAST_RENJU.renju_find_winning_moves(
                self.board.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                target_color,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            return out[:n].tolist()
        return self._find_winning_moves_py(target_color)

    def tactics(
        self,
        vcf_depth: int = 0,
        vcf_budget: int = 0,
        vct_depth: int = 0,
        vct_budget: int = 0,
    ) -> tuple[int, list[int]]:
        """현재 차례의 전술 상태 `(code, moves)`를 반환합니다 (C 라이브러리 필요, 없으면 `(TAC_NONE, [])`).

        code:
            TAC_NONE(0)    : 특이 사항 없음
            TAC_WIN_NOW(1) : moves = 즉시 5목 자리
            TAC_FORCED(2)  : moves = [상대 5목을 막는 유일한 자리]
            TAC_LOSE(3)    : 상대 5목 자리 2곳 이상 또는 막을 자리가 흑 금수 (moves = 상대 5목 자리)
            TAC_VCF_WIN(4) : moves = [연속 4(VCF) 필승 수순의 첫 수] (vcf_depth > 0 일 때만 탐색)
            TAC_VCT_WIN(5) : moves = [4·열린 3 위협(VCT) 필승 수순의 첫 수] (vct_depth > 0 일 때만 탐색)
        """
        if self.done or _FAST_RENJU is None or not self.board.flags.c_contiguous:
            return TAC_NONE, []
        code = _FAST_RENJU.renju_tactics(
            self.board.ctypes.data,
            int(self.current_player),
            int(vcf_depth),
            int(vcf_budget),
            int(vct_depth),
            int(vct_budget),
            _TAC_OUT_PTR,
            _TAC_N_PTR,
        )
        n = int(_TAC_N[0])
        return int(code), (_TAC_OUT[:n].tolist() if n else [])

    def _find_winning_moves_py(self, target_color: int) -> list[int]:
        color_2d = self.board == target_color
        if int(np.count_nonzero(color_2d)) < 4:
            return []

        empty_2d = self.board == EMPTY
        axis_counts = self._count_axis_stones(color_2d)
        cand_indices = np.flatnonzero((empty_2d & np.any(axis_counts >= 4, axis=0)).reshape(-1))
        wins: list[int] = []
        check_fn = self._is_exact_five if target_color == BLACK else self._is_five_or_more
        for idx in cand_indices:
            act = int(idx)
            r, c = divmod(act, BOARD_SIZE)
            self.board[r, c] = target_color
            is_win = check_fn(r, c, target_color)
            self.board[r, c] = EMPTY
            if is_win:
                wins.append(act)
        return wins

    def get_legal_mask(self) -> np.ndarray:
        """합법수 여부를 나타내는 길이 225의 boolean 마스크를 반환합니다."""
        if self.done:
            return np.zeros(NUM_CELLS, dtype=np.bool_)

        if _FAST_RENJU is not None and self.board.flags.c_contiguous:
            mask = np.empty(NUM_CELLS, dtype=np.bool_)
            _FAST_RENJU.renju_get_legal_mask(
                self.board.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                int(self.current_player),
                mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            return mask
        return self._get_legal_mask_py()

    def _get_legal_mask_py(self) -> np.ndarray:
        empty_2d = self.board == EMPTY
        if self.current_player == WHITE:
            return empty_2d.reshape(-1)

        # 흑돌이 4개 미만이면 장목/4-4/3-3 금수가 성립할 수 없음
        black_2d = self.board == BLACK
        if int(np.count_nonzero(black_2d)) < 4:
            return empty_2d.reshape(-1)

        # 장목/같은줄 4-4(단일 축 >= 4) 또는 3-3/4-4(2개 이상 축 각각 >= 2) 가능 위치만 검사
        axis_counts = self._count_axis_stones(black_2d)
        possible_forbidden = np.any(axis_counts >= 4, axis=0) | (np.sum(axis_counts >= 2, axis=0) >= 2)

        mask = empty_2d.reshape(-1).copy()
        cand_indices = np.flatnonzero((empty_2d & possible_forbidden).reshape(-1))
        for idx in cand_indices:
            r, c = divmod(int(idx), BOARD_SIZE)
            if self._get_forbidden_reason_py(r, c) is not None:
                mask[idx] = False
        return mask

    def step(self, action: int, *, check_legal: bool = True) -> tuple[bool, int]:
        """현재 차례 플레이어가 `action`(0..224)에 착수합니다.

        Args:
            action: 1차원 좌표 인덱스 `row * 15 + col` (0..224).
            check_legal: True(기본값)면 범위, 빈칸 여부, 흑 금수 여부를 검증합니다.

        Returns:
            (done, winner): 종료 여부와 승자 (BLACK=1, WHITE=-1, 진행중/무승부=0).
        """
        if self.done:
            raise ValueError("이미 종료된 게임에는 착수할 수 없습니다.")
        if not (0 <= action < NUM_CELLS):
            raise ValueError(f"행동 인덱스가 범위 [0, {NUM_CELLS - 1}]를 벗어났습니다: {action}")

        r, c = divmod(action, BOARD_SIZE)
        if self.board[r, c] != EMPTY:
            raise ValueError(f"이미 돌이 놓인 위치입니다: ({r}, {c})")
        if check_legal and self.current_player == BLACK and self.is_forbidden(r, c):
            raise ValueError(f"흑 금수 위치입니다: ({r}, {c}) (action={action})")

        player = self.current_player
        self.board[r, c] = player
        self.move_history.append(action)

        # 승패 및 무승부 판정
        won = (
            self._is_exact_five(r, c, BLACK)
            if player == BLACK
            else self._is_five_or_more(r, c, WHITE)
        )
        if won:
            self.done = True
            self.winner = player
        elif len(self.move_history) >= NUM_CELLS:
            self.done = True
            self.winner = EMPTY

        self.current_player = -player
        return self.done, self.winner

    def undo(self) -> int:
        """마지막 착수를 되돌리고 이전 상태로 복원합니다. 되돌린 action을 반환합니다."""
        if not self.move_history:
            raise ValueError("되돌릴 착수 기록이 없습니다.")
        action = self.move_history.pop()
        r, c = divmod(action, BOARD_SIZE)
        self.board[r, c] = EMPTY
        self.done = False
        self.winner = EMPTY
        self.current_player = -self.current_player
        return action

    def render(self) -> str:
        """15x15 보드를 읽기 쉬운 ASCII 문자열로 반환합니다."""
        symbols = {EMPTY: ".", BLACK: "X", WHITE: "O"}
        header = "   " + " ".join(chr(ord("a") + c) for c in range(BOARD_SIZE))
        lines = [header]
        for r in range(BOARD_SIZE - 1, -1, -1):
            row_str = " ".join(symbols[int(self.board[r, c])] for c in range(BOARD_SIZE))
            lines.append(f"{r + 1:2d} {row_str}")
        return "\n".join(lines)
