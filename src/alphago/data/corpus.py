"""여러 출처의 렌주 기보를 RenjuEnv로 재검증하고, 대칭 중복을 제거해 하나의 코퍼스로 저장합니다.

코퍼스 포맷 (기존 `preprocess.save_split` 포맷 + 추가 필드):
    - moves:       uint8[total_moves]   착수 인덱스 (row * 15 + col)
    - offsets:     int64[num_games + 1]
    - results:     int8[num_games]      흑 기준 승패: +1 흑승, -1 백승, 0 무승부/미상
    - value_valid: uint8[num_games]     1이면 results를 value 타깃으로 사용 가능
    - source_ids:  uint8[num_games]     SOURCE_IDS 참고
    - years:       int16[num_games]
    - game_ids:    int32[num_games]     출처 내부 ID (없으면 순번)
    - policy_start: uint8[num_games]    이 수 이전은 대회가 지정한 오프닝이므로 policy 타깃에서 제외
    - black_elo, white_elo: int16[num_games]  엔진/선수 레이팅 (미상 0)
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.env.renju import BLACK, BOARD_SIZE, EMPTY, NUM_CELLS, RenjuEnv

SOURCE_IDS: dict[str, int] = {
    "renjunet": 0,
    "gomocup": 1,
}


@dataclass(slots=True)
class RawGame:
    """파서가 만든 검증 전 기보. `result`는 흑 기준(+1/-1/0), 알 수 없으면 None."""

    source: str
    moves: list[int]
    result: int | None
    year: int = 0
    game_id: int = 0
    policy_start: int = 0
    black_elo: int = 0
    white_elo: int = 0
    meta: dict = field(default_factory=dict)


@dataclass(slots=True)
class CleanGame:
    source: str
    moves: list[int]
    result: int
    value_valid: bool
    year: int
    game_id: int
    policy_start: int = 0
    black_elo: int = 0
    white_elo: int = 0


def validate_renju_game(raw: RawGame, *, min_moves: int = 5) -> tuple[CleanGame | None, str]:
    """기보를 렌주 규칙으로 다시 두어 보고 (정제된 기보 또는 None, 상태 코드)를 반환합니다.

    - 범위 밖/중복 착수: 데이터 오류로 판 전체 제외 ("invalid_move")
    - 흑 금수 착수: 렌주 규칙상 그 수에서 흑 패배. 금수 직전까지만 남기고 결과는 백승 ("forbidden_truncated")
    - 오목 완성: 그 수까지 남기고 결과는 보드에서 판정한 승자 ("five", 기록과 다르면 "five_mismatch")
    - 오목 없이 끝남(기권/시간패/합의): 기록된 결과를 쓰고, 기록이 없으면 value 미사용 ("no_five"/"no_five_unknown")
    """
    env = RenjuEnv()
    moves = raw.moves
    kept: list[int] = []
    status = None
    result: int | None = None

    for action in moves:
        if not (0 <= action < NUM_CELLS):
            return None, "invalid_move"
        r, c = divmod(int(action), BOARD_SIZE)
        if env.board[r, c] != EMPTY:
            return None, "invalid_move"
        if env.current_player == BLACK and env.is_forbidden(r, c):
            status = "forbidden_truncated"
            result = -1
            break
        done, winner = env.step(int(action), check_legal=False)
        kept.append(int(action))
        if done:
            result = int(winner)
            if winner == EMPTY:
                status = "full_board"
            elif raw.result is None or raw.result == winner:
                status = "five"
            else:
                status = "five_mismatch"
            break

    if len(kept) < min_moves:
        return None, "too_short"

    if status is None:
        if raw.result is None:
            status, result, value_valid = "no_five_unknown", 0, False
        else:
            status, result, value_valid = "no_five", int(raw.result), True
    else:
        value_valid = True

    return (
        CleanGame(
            source=raw.source,
            moves=kept,
            result=int(result),
            value_valid=value_valid,
            year=raw.year,
            game_id=raw.game_id,
            policy_start=min(raw.policy_start, len(kept)),
            black_elo=raw.black_elo,
            white_elo=raw.white_elo,
        ),
        status,
    )


def _build_symmetry_tables() -> np.ndarray:
    """D4 8대칭 각각에 대한 착수 인덱스 변환표 `int16[8, 225]`."""
    idx = np.arange(NUM_CELLS).reshape(BOARD_SIZE, BOARD_SIZE)
    tables = np.empty((8, NUM_CELLS), dtype=np.int16)
    for sym in range(8):
        grid = np.rot90(idx, k=sym % 4)
        if sym >= 4:
            grid = np.flip(grid, axis=-1)
        # grid[r, c] = 원래 인덱스 → 원래 인덱스가 변환 후 어디로 가는지 역으로 기록
        tables[sym, grid.reshape(-1)] = np.arange(NUM_CELLS)
    return tables


SYMMETRY_TABLES = _build_symmetry_tables()


def canonical_key(moves: list[int] | np.ndarray) -> bytes:
    """8대칭 중 사전순 최소 수순을 바이트로 반환합니다 (대칭 중복 판 제거용)."""
    arr = np.asarray(moves, dtype=np.int16)
    variants = SYMMETRY_TABLES[:, arr].astype(np.uint8)
    best = min(variants[s].tobytes() for s in range(8))
    return best


def dedup_games(games: list[CleanGame], seen: set[bytes] | None = None) -> tuple[list[CleanGame], int]:
    """대칭까지 고려해 동일 수순의 판을 제거합니다. `seen`을 넘기면 출처 간 중복도 제거합니다."""
    seen = set() if seen is None else seen
    out: list[CleanGame] = []
    dup = 0
    for g in games:
        key = canonical_key(g.moves)
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        out.append(g)
    return out, dup


def save_corpus(path: Path, games: list[CleanGame]) -> dict[str, int]:
    n = len(games)
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(g.moves) for g in games])
    moves = np.empty(int(offsets[-1]), dtype=np.uint8)
    for i, g in enumerate(games):
        moves[offsets[i] : offsets[i + 1]] = g.moves
    results = np.array([g.result for g in games], dtype=np.int8)
    value_valid = np.array([g.value_valid for g in games], dtype=np.uint8)
    np.savez_compressed(
        path,
        moves=moves,
        offsets=offsets,
        results=results,
        value_valid=value_valid,
        source_ids=np.array([SOURCE_IDS[g.source] for g in games], dtype=np.uint8),
        years=np.array([g.year for g in games], dtype=np.int16),
        game_ids=np.array([g.game_id for g in games], dtype=np.int32),
        policy_start=np.array([g.policy_start for g in games], dtype=np.uint8),
        black_elo=np.array([g.black_elo for g in games], dtype=np.int16),
        white_elo=np.array([g.white_elo for g in games], dtype=np.int16),
    )
    return {
        "num_games": n,
        "num_positions": int(offsets[-1]),
        "value_valid_games": int(value_valid.sum()),
        "black_wins": int(np.sum(results == 1)),
        "white_wins": int(np.sum(results == -1)),
        "draws_or_unknown": int(np.sum(results == 0)),
    }
